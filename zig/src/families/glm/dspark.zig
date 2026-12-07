//! DSpark's drafter for GLM-5.3-Flash: the release's Qwen3 backbone over six tapped target layers,
//! a rank-256 Markov head over the whole vocabulary and a confidence head.
//!
//! The release (RedHatAI/GLM-5.3-Flash-speculator.dspark) carries its own embed_tokens and lm_head
//! (the DFlash2 drafter shares the target's) and six tapped layers (20, 28, 32, 36, 40, 44). Its head
//! is the draft backbone's lm_head with the Markov bias added in draft space: <lm_head[v], h> +
//! <markov_w2[v], markov_w1[prev]>. Both terms are one linear over the row [h | markov_w1[prev]]
//! against the fused [lm_head | w2] weight, so a draft row's logits come out of a single GEMM.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const mm = @import("cuda_mm.zig");
const glue = @import("cuda_glue.zig");
const dl = @import("dspark_load.zig");

pub const D = dl.HIDDEN;
pub const HEADS = dl.HEADS;
pub const KV = dl.KV_HEADS;
pub const HD = dl.HEAD_DIM;
pub const FF = dl.FF;
pub const VOCAB = dl.VOCAB;
pub const BLOCK = dl.BLOCK;
/// GLM-5.3-Flash's swiglu clamp (config swiglu_limit; the draft's own is the verifier's).
pub const SWIGLU_LIMIT: f32 = 10.0;
pub const RANK = dl.MARKOV_RANK;
/// The checkpoint's mask token (the block pass seeds rows 1.. with it).
pub const MASK = dl.MASK;
pub const SLOTS = dl.TAPS.len;
/// Bytes of one DSpark tap row: six slots, through `df_tap6` (not DFlash2's five-slot `df_tap`).
pub const TAP_ROW: usize = SLOTS * D * 2;
pub const WINDOW = dl.WINDOW;
pub const EPS: f32 = 1e-5;
pub const THETA: f32 = 10000.0;
/// Rows an ingest takes at once: a prompt chunk is folded through in these.
pub const ING: usize = 256;

/// What the loader needs from the engine: its driver and stream (the same on every rank).
pub const Ctx = struct { d: *const cuda.Driver, stream: cuda.Stream };

/// A linear as loaded: tiled bf16 [n][k] and the two shapes.
pub const Lin = struct { w: mm.Tiled, n: usize, k: usize };

pub const Layer = struct {
    in_norm: u64 = 0,
    post_norm: u64 = 0,
    q_norm: u64 = 0,
    k_norm: u64 = 0,
    qkv: Lin = undefined, // [D + 2 * KV * HD][D]
    o: Lin = undefined, // [D][HEADS * HD]
    gu: Lin = undefined, // [2 * FF][D]
    down: Lin = undefined, // [D][FF]
};

pub const Weights = struct {
    embed: u64 = 0, // bf16 [VOCAB][D]
    fc: Lin = undefined, // [D][SLOTS * D], DSpark's six slots
    hidden_norm: u64 = 0,
    norm: u64 = 0,
    lm: Lin = undefined, // [VOCAB][D]: the draft backbone's head
    w2: Lin = undefined, // [VOCAB][RANK]: the Markov bias's output side
    markov_w1: u64 = 0, // bf16 [VOCAB][RANK]
    conf_w: u64 = 0, // bf16 [D + RANK] as stored
    conf_b: u64 = 0, // bf16 [1]
    inv: u64 = 0, // fp32 [HD / 2] RoPE inverse frequencies (theta 10000)
    layers: []Layer = &.{},
    buf: cuda.DeviceBuffer = undefined,
};

/// A bump allocator over the drafter's one device buffer.
const Bump = struct {
    base: u64,
    at: u64 = 0,
    fn take(b: *Bump, n: u64) u64 {
        const p = b.base + b.at;
        b.at += std.mem.alignForward(u64, n, 256);
        return p;
    }
};

fn bytes(gpa: std.mem.Allocator, ck: anytype, name: []const u8, want: []const usize) ![]const u8 {
    _ = gpa;
    return (try ck.expect(name, .bf16, want)).bytes;
}

/// `src` bf16 [n][k] tiled for glm_mm and uploaded at `dst` (host-side pack, no staging buffer).
fn tiledUp(gpa: std.mem.Allocator, x: Ctx, st: []u8, dst: u64, src: []const u8, n: usize, k: usize) !void {
    const tiles = try gpa.alloc(u16, (n + 127) / 128 * 128 * k);
    defer gpa.free(tiles);
    const s: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, src));
    cuda.qmmf.packBf16(tiles, s, n, k);
    const raw = std.mem.sliceAsBytes(tiles);
    if (raw.len > st.len) return error.StageTooSmall;
    @memcpy(st[0..raw.len], raw);
    try x.d.check(x.d.api.cuMemcpyHtoDAsync_v2(dst, st.ptr, raw.len, x.stream.handle), "cuMemcpyHtoDAsync");
}

/// The release's tensors under `dir`. Every rank loads the whole drafter (5.1 GiB of bf16 at five
/// layers; the embed and the fused head are 2.5 GiB of it).
pub fn fill(gpa: std.mem.Allocator, io: std.Io, x: Ctx, dir: []const u8) !Weights {
    const c = try dl.read(gpa, io, dir);
    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    defer core.checkpoint.cache.close(&ck);

    var w: Weights = .{ .layers = try gpa.alloc(Layer, c.layers) };
    errdefer gpa.free(w.layers);

    const lin_bytes = struct {
        fn of(n: usize, k: usize) u64 {
            const npad = (n + 127) / 128 * 128; // qmmf.packBf16 pads the rows to 128
            return @as(u64, npad) * k * 2;
        }
    }.of;
    var total: u64 = 0;
    total += VOCAB * D * 2; // embed
    total += lin_bytes(VOCAB, D) + lin_bytes(VOCAB, RANK); // lm_head, w2
    total += VOCAB * RANK * 2; // w1
    total += D * 2 + (D + RANK) * 2 + 2 + (HD / 2) * 4; // norms, conf, inv
    total += lin_bytes(D, SLOTS * D);
    for (0..c.layers) |_| {
        total += 2 * D * 2 + 2 * HD * 2; // in/post norms, q/k norms
        total += lin_bytes(D + 2 * KV * HD, D) + lin_bytes(D, HEADS * HD);
        total += lin_bytes(2 * FF, D) + lin_bytes(D, FF);
    }
    total += 1 << 20; // every take is aligned up to 256 bytes: the sum is exact, the layout is not
    w.buf = try cuda.DeviceBuffer.alloc(x.d, total);
    var b: Bump = .{ .base = w.buf.ptr };
    // The copies stage through pinned host memory: cuMemcpyHtoDAsync refuses pageable
    // memory (CUDA_ERROR_INVALID_VALUE), and the tensors here are file mappings or heap arrays.
    var stage = try cuda.memory.HostBuffer.alloc(x.d, @max(VOCAB * D * 2, VOCAB * (D + RANK) * 2));
    defer stage.free();
    const up = struct {
        fn go(ctx: Ctx, st: []u8, dst: u64, src: []const u8) !void {
            @memcpy(st[0..src.len], src);
            try ctx.d.check(ctx.d.api.cuMemcpyHtoDAsync_v2(dst, st.ptr, src.len, ctx.stream.handle), "cuMemcpyHtoDAsync");
        }
    }.go;

    w.embed = b.take(VOCAB * D * 2);
    try up(x, stage.slice(u8), w.embed, try bytes(gpa, &ck, "embed_tokens.weight", &.{ VOCAB, D }));

    { // the two heads the pick sums: the backbone's lm_head and the Markov bias's output side
        const dst = b.take(lin_bytes(VOCAB, D));
        try tiledUp(gpa, x, stage.slice(u8), dst, try bytes(gpa, &ck, "lm_head.weight", &.{ VOCAB, D }), VOCAB, D);
        w.lm = .{ .w = .{ .w = dst, .n = VOCAB, .k = D }, .n = VOCAB, .k = D };
        const dst2 = b.take(lin_bytes(VOCAB, RANK));
        try tiledUp(gpa, x, stage.slice(u8), dst2, try bytes(gpa, &ck, "markov_head.markov_w2.weight", &.{ VOCAB, RANK }), VOCAB, RANK);
        w.w2 = .{ .w = .{ .w = dst2, .n = VOCAB, .k = RANK }, .n = VOCAB, .k = RANK };
    }
    w.markov_w1 = b.take(VOCAB * RANK * 2);
    try up(x, stage.slice(u8), w.markov_w1, try bytes(gpa, &ck, "markov_head.markov_w1.weight", &.{ VOCAB, RANK }));

    w.hidden_norm = b.take(D * 2);
    try up(x, stage.slice(u8), w.hidden_norm, try bytes(gpa, &ck, "hidden_norm.weight", &.{D}));
    w.norm = b.take(D * 2);
    try up(x, stage.slice(u8), w.norm, try bytes(gpa, &ck, "norm.weight", &.{D}));
    w.conf_w = b.take((D + RANK) * 2);
    try up(x, stage.slice(u8), w.conf_w, try bytes(gpa, &ck, "confidence_head.proj.weight", &.{ 1, D + RANK }));
    w.conf_b = b.take(2);
    try up(x, stage.slice(u8), w.conf_b, try bytes(gpa, &ck, "confidence_head.proj.bias", &.{1}));

    { // the RoPE inverse frequencies, fp32: theta^(-2i / HD)
        const inv = try gpa.alloc(f32, HD / 2);
        defer gpa.free(inv);
        for (inv, 0..) |*v, i| v.* = std.math.pow(f32, THETA, -@as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(HD)));
        w.inv = b.take((HD / 2) * 4);
        try up(x, stage.slice(u8), w.inv, std.mem.sliceAsBytes(inv));
    }

    { // fc over the six slots
        const dst = b.take(lin_bytes(D, SLOTS * D));
        try tiledUp(gpa, x, stage.slice(u8), dst, try bytes(gpa, &ck, "fc.weight", &.{ D, SLOTS * D }), D, SLOTS * D);
        w.fc = .{ .w = .{ .w = dst, .n = D, .k = SLOTS * D }, .n = D, .k = SLOTS * D };
    }

    for (w.layers, 0..) |*l, i| {
        var nb: [8][96]u8 = undefined;
        const nm = struct {
            fn of(buf: *[96]u8, li: usize, comptime rel: []const u8) ![]const u8 {
                return std.fmt.bufPrint(buf, "layers.{d}." ++ rel, .{li});
            }
        }.of;
        l.in_norm = b.take(D * 2);
        try up(x, stage.slice(u8), l.in_norm, try bytes(gpa, &ck, try nm(&nb[0], i, "input_layernorm.weight"), &.{D}));
        l.post_norm = b.take(D * 2);
        try up(x, stage.slice(u8), l.post_norm, try bytes(gpa, &ck, try nm(&nb[1], i, "post_attention_layernorm.weight"), &.{D}));
        l.q_norm = b.take(HD * 2);
        try up(x, stage.slice(u8), l.q_norm, try bytes(gpa, &ck, try nm(&nb[2], i, "self_attn.q_norm.weight"), &.{HD}));
        l.k_norm = b.take(HD * 2);
        try up(x, stage.slice(u8), l.k_norm, try bytes(gpa, &ck, try nm(&nb[3], i, "self_attn.k_norm.weight"), &.{HD}));
        const q = try nm(&nb[4], i, "self_attn.q_proj.weight");
        const k = try nm(&nb[5], i, "self_attn.k_proj.weight");
        const v = try nm(&nb[6], i, "self_attn.v_proj.weight");
        const o = try nm(&nb[7], i, "self_attn.o_proj.weight");
        // qkv stacked [D + 2 * KV * HD][D]
        {
            const dst = b.take(lin_bytes(D + 2 * KV * HD, D));
            const n = D + 2 * KV * HD;
            const host = try gpa.alloc(u16, n * D);
            defer gpa.free(host);
            const qb: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, try bytes(gpa, &ck, q, &.{ HEADS * HD, D })));
            const kb: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, try bytes(gpa, &ck, k, &.{ KV * HD, D })));
            const vb: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, try bytes(gpa, &ck, v, &.{ KV * HD, D })));
            @memcpy(host[0..D * D], qb[0 .. D * D]);
            @memcpy(host[D * D ..][0 .. KV * HD * D], kb);
            @memcpy(host[(D + KV * HD) * D ..][0 .. KV * HD * D], vb);
            try tiledUp(gpa, x, stage.slice(u8), dst, std.mem.sliceAsBytes(host), n, D);
            l.qkv = .{ .w = .{ .w = dst, .n = n, .k = D }, .n = n, .k = D };
        }
        { // o [D][HEADS * HD]
            const dst = b.take(lin_bytes(D, HEADS * HD));
            try tiledUp(gpa, x, stage.slice(u8), dst, try bytes(gpa, &ck, o, &.{ D, HEADS * HD }), D, HEADS * HD);
            l.o = .{ .w = .{ .w = dst, .n = D, .k = HEADS * HD }, .n = D, .k = HEADS * HD };
        }
        { // gate | up stacked [2 * FF][D]
            const dst = b.take(lin_bytes(2 * FF, D));
            const host = try gpa.alloc(u16, 2 * FF * D);
            defer gpa.free(host);
            const gt: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, try bytes(gpa, &ck, try nm(&nb[0], i, "mlp.gate_proj.weight"), &.{ FF, D })));
            const ut: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, try bytes(gpa, &ck, try nm(&nb[1], i, "mlp.up_proj.weight"), &.{ FF, D })));
            @memcpy(host[0 .. FF * D], gt);
            @memcpy(host[FF * D ..][0 .. FF * D], ut);
            try tiledUp(gpa, x, stage.slice(u8), dst, std.mem.sliceAsBytes(host), 2 * FF, D);
            l.gu = .{ .w = .{ .w = dst, .n = 2 * FF, .k = D }, .n = 2 * FF, .k = D };
        }
        { // down [D][FF]
            const dst = b.take(lin_bytes(D, FF));
            try tiledUp(gpa, x, stage.slice(u8), dst, try bytes(gpa, &ck, try nm(&nb[2], i, "mlp.down_proj.weight"), &.{ D, FF }), D, FF);
            l.down = .{ .w = .{ .w = dst, .n = D, .k = FF }, .n = D, .k = FF };
        }
    }
    try x.stream.synchronize();
    return w;
}

test "GLM DSpark: the drafter's loader and teardown analyze" {
    _ = &fill; // the whole load path is analyzed here, without a device
    _ = &Drafter.deinit;
    _ = &tapsOf;
    _ = &restart;
    _ = &noteVerify;
    try std.testing.expectEqual(@as(usize, 6), SLOTS);
}

/// The draft's own keys and values a layer, head-major [KV][capacity][HD] (block_attention's table
/// reads a head's rows at the length the pass is given, so the ingest writes at that same stride).
pub const Caches = struct {
    buf: cuda.DeviceBuffer,
    layer_bytes: u64,
    capacity: usize,

    pub fn init(d: *const cuda.Driver, layers: usize, capacity: usize) !Caches {
        const one = @as(u64, capacity) * KV * HD * 2;
        var b = try cuda.DeviceBuffer.alloc(d, one * 2 * layers);
        errdefer b.free();
        return .{ .buf = b, .layer_bytes = one * 2, .capacity = capacity };
    }

    pub fn deinit(c: *Caches) void {
        c.buf.free();
    }

    pub fn keys(c: *const Caches, l: usize) u64 {
        return c.buf.ptr + l * c.layer_bytes;
    }

    pub fn values(c: *const Caches, l: usize) u64 {
        return c.keys(l) + @as(u64, c.capacity) * KV * HD * 2;
    }
};

/// The pass's scratch: one block of BLOCK rows, its logits over the whole vocabulary.
const Off = struct {
    /// A chunk's positions for `rowsFrom` (it reads `pos[r]`, it does not take a scalar).
    ipos: u64,
    x: u64,
    y: u64,
    qkv: u64,
    qh: u64,
    kb: u64,
    vb: u64,
    att: u64,
    o32: u64,
    d32: u64,
    hn: u64,
    lm: u64,
    mk: u64,
    ix: u64 = 0,
    iy: u64 = 0,
    iqkv: u64 = 0,
    ids: u64,
    pos: u64,
    lens: u64,
    table: u64,
    picks: u64,
    /// swiglu's 64-sums: FF / 512 blocks of 64 floats a row.
    xs: u64,
};

fn scratchBytes(prompt_rows: usize) u64 {
    const rows = BLOCK;
    var n: u64 = 0;
    n += rows * D * 2 * 2; // x, y
    n += rows * (D + 2 * KV * HD) * 2; // qkv
    n += rows * HEADS * HD * 2 + 2 * rows * KV * HD * 2; // qh, kb, vb
    n += rows * HEADS * HD * 2; // att
    n += 2 * rows * D * 4; // o32, d32: the residuals' fp32 partials
    n += rows * (D + RANK) * 2; // hn
    n += 2 * rows * VOCAB * 4; // lm, mk
    n += rows * 4 * 2 + 4 + 16 + rows * 4; // ids, pos, lens, table, picks
    n += ING * D * 2 * 2 + ING * (D + 2 * KV * HD) * 2; // the ingest's own rows
    n += prompt_rows * TAP_ROW + @import("dflash.zig").STEP_ROWS * TAP_ROW; // the tap buffers
    return n + 4096;
}

pub const Drafter = struct {
    w: Weights,
    ba: cuda.block_attention.BlockAttention,
    qk: cuda.qk_rows.QkRows,
    round: cuda.tree_round.Kernels,
    tap: cuda.Function,
    module: cuda.Module,
    round_module: cuda.Module,
    taps_ing: u64 = 0, // prompt chunks' tap rows (the target forward writes them)
    taps_step: u64 = 0, // a verify's rows
    slots: std.ArrayList(Slot) = .empty,
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    mm_module: cuda.Module,
    mm: mm.Kernels,
    glue_module: cuda.Module,
    glue: glue.Kernels,
    /// The linears' K-slice partials (glm_mm writes them when splitK picks more than one slice):
    /// sized for this pass's widest GEMM.
    part: u64 = 0,
    part_buf: ?cuda.DeviceBuffer = null,
    buf: cuda.DeviceBuffer,
    o: Off,

    /// The kernels and scratch a draft pass needs, with no weights: the checkpoint loader fills `w`
    /// and the device tests hand in invented ones.
    pub fn init(gpa: std.mem.Allocator, x: Ctx, prompt_rows: usize) !*Drafter {
        const dr = try gpa.create(Drafter);
        errdefer gpa.destroy(dr);
        dr.gpa = gpa;
        dr.d = x.d;
        dr.stream = x.stream;
        dr.slots = .empty; // create() leaves defaults unset: the list is assigned here
        dr.module = try cuda.Module.load(x.d, cuda.kernels.glm_dflash);
        errdefer dr.module.unload();
        dr.tap = try dr.module.function("df_tap6");
        dr.taps_ing = 0;
        dr.taps_step = 0;
        dr.ba = try cuda.block_attention.BlockAttention.load(x.d, HD);
        errdefer dr.ba.unload();
        dr.qk = try cuda.qk_rows.QkRows.load(x.d);
        errdefer dr.qk.unload();
        dr.round_module = try cuda.Module.load(x.d, cuda.kernels.tree_round);
        dr.round = try cuda.tree_round.Kernels.resolve(dr.round_module);
        // The drafter keeps its own copies of the two modules the pass reads: a kernel handle is only
        // valid while its module lives, so the modules outlive the Kernels they were resolved from.
        dr.mm_module = try cuda.Module.load(x.d, cuda.kernels.glm_mm);
        errdefer dr.mm_module.unload();
        dr.mm = try mm.Kernels.load(dr.mm_module);
        dr.glue_module = try cuda.Module.load(x.d, cuda.kernels.glm_glue);
        errdefer dr.glue_module.unload();
        dr.glue = try glue.Kernels.load(dr.glue_module);
        dr.buf = try cuda.DeviceBuffer.alloc(x.d, scratchBytes(prompt_rows));
        errdefer dr.buf.free();
        var at: u64 = dr.buf.ptr;
        const take = struct {
            fn go(a: *u64, n: u64) u64 {
                const p = a.*;
                a.* += std.mem.alignForward(u64, n, 256);
                return p;
            }
        }.go;
        const rows = BLOCK;
        dr.o = .{
            .ipos = take(&at, ING * 4),
            .x = take(&at, rows * D * 2),
            .y = take(&at, rows * D * 2),
            .qkv = take(&at, rows * (D + 2 * KV * HD) * 2),
            .qh = take(&at, rows * HEADS * HD * 2),
            .kb = take(&at, rows * KV * HD * 2),
            .vb = take(&at, rows * KV * HD * 2),
            .att = take(&at, rows * HEADS * HD * 2),
            .o32 = take(&at, rows * D * 4),
            .d32 = take(&at, rows * D * 4),
            .hn = take(&at, rows * (D + RANK) * 2),
            .lm = take(&at, rows * VOCAB * 4),
            .mk = take(&at, rows * VOCAB * 4),
            .ids = take(&at, rows * 4),
            .pos = take(&at, rows * 4),
            .lens = take(&at, 4),
            .table = take(&at, 16),
            .picks = take(&at, rows * 4),
            .xs = take(&at, rows * (FF / 512 + 1) * 64 * 4),
        };
        const tap_row: u64 = TAP_ROW;
        dr.taps_ing = take(&at, prompt_rows * tap_row);
        dr.taps_step = take(&at, @import("dflash.zig").STEP_ROWS * tap_row);
        dr.o.ix = take(&at, ING * D * 2);
        dr.o.iy = take(&at, ING * D * 2);
        dr.o.iqkv = take(&at, ING * (D + 2 * KV * HD) * 2);
        return dr;
    }

    /// `dir`'s checkpoint into `dr` (init first): the release's own embed, lm_head and Markov head.
    pub fn load(dr: *Drafter, io: std.Io, dir: []const u8) !void {
        dr.w = try fill(dr.gpa, io, .{ .d = dr.d, .stream = dr.stream }, dir);
        try dr.holdPartials();
    }

    /// The linears' K-slice partials, sized once the weights say how wide the GEMMs are. A caller that
    /// sets `w` itself (the device tests) calls this too; the alternative is a null `part`, which
    /// `glm_mm` writes through and turns into an illegal address at 0x0.
    pub fn holdPartials(dr: *Drafter) !void {
        const n_bytes = @max(mm.partBytes(BLOCK, dr.w.lm.w), mm.partBytes(ING, dr.w.fc.w));
        if (n_bytes == 0) return;
        dr.part_buf = try cuda.DeviceBuffer.alloc(dr.d, n_bytes);
        dr.part = dr.part_buf.?.ptr;
    }

    fn slot(dr: *Drafter, i: u32) !*Slot {
        if (i >= dr.slots.items.len) try dr.slots.appendNTimes(dr.gpa, .{}, i + 1 - dr.slots.items.len);
        return &dr.slots.items[i];
    }

    /// The slot's caches, made on first use at the window and a block.
    fn cache(dr: *Drafter, i: u32) !*Caches {
        const s = try dr.slot(i);
        if (s.caches == null) s.caches = try Caches.init(dr.d, dr.w.layers.len, WINDOW + BLOCK);
        return &s.caches.?;
    }

    pub fn deinit(dr: *Drafter, gpa: std.mem.Allocator) void {
        for (dr.slots.items) |*s| if (s.caches) |*c| c.deinit();
        dr.slots.deinit(gpa);
        dr.round_module.unload();
        dr.mm_module.unload();
        dr.glue_module.unload();
        dr.module.unload();
        dr.buf.free();
        if (dr.part_buf) |*b| b.free();
        dr.ba.unload();
        if (dr.w.layers.len > 0) { // a test's invented weights are not the drafter's device buffer
            dr.w.buf.free();
            gpa.free(dr.w.layers);
        }
        gpa.destroy(dr);
    }

    /// Context rows at pos0..: the six taps through fc and the hidden norm, then each layer's k, v
    /// into the caches at the stride `len` the block pass reads them with.
    pub fn ingest(dr: *Drafter, e: anytype, taps: u64, rows: usize, pos0: usize, len: usize, caches: *const Caches) !void {
        var done: usize = 0;
        while (done < rows) {
            const n = @min(rows - done, ING);
            try mm.matmul(&e.m.mm, e.stream, taps + done * SLOTS * D * 2, SLOTS * D, dr.w.fc.w, dr.o.ix, dr.part, n, false, false);
            try glue.rmsnorm(set(e), e.stream, dr.o.ix, D, dr.w.hidden_norm, dr.o.iy, D, null, EPS, n, D);
            for (dr.w.layers, 0..) |l, li| {
                try mm.matmul(&e.m.mm, e.stream, dr.o.iy, D, l.qkv.w, dr.o.iqkv, dr.part, n, false, false);
                const src: cuda.qk_rows.Src = .{
                    .q = 0, .q_ld = 0, .q_hs = 0,
                    .k = dr.o.iqkv + D * 2, .k_ld = D + 2 * KV * HD, .k_hs = HD,
                    .v = dr.o.iqkv + (D + KV * HD) * 2, .v_ld = D + 2 * KV * HD, .v_hs = HD,
                };
                const sh: cuda.qk_rows.Shape = .{ .norm_k = l.k_norm, .norms_bf16 = true, .inv = dr.w.inv, .rot = HD, .eps = EPS };
                const out: cuda.qk_rows.Out = .{ .q = 0, .k = 0, .v = 0, .kc = caches.keys(li), .vc = caches.values(li), .len = len };
                // rowsFrom reads pos[r]: the chunk's positions go to the device first.
                var ipos: [ING]i32 = undefined;
                for (0..n) |r| ipos[r] = @intCast(pos0 + done + r);
                try cuda.copy_source.enqueue(e.d, dr.o.ipos, std.mem.sliceAsBytes(ipos[0..n]), e.stream);
                try dr.qk.rowsFrom(e.stream, src, .{ .h = 0, .hk = KV, .dim = HD }, sh, dr.o.ipos, null, out, n);
            }
            done += n;
        }
    }

    /// One block at anchor `p` over the context `len`: BLOCK greedy drafts into `out`, the Markov chain
    /// applied row by row from the anchor's token, then each row's own pick.
    pub fn block(dr: *Drafter, e: anytype, caches: *const Caches, anchor: u32, p: usize, len: usize, out: []u32) !void {
        if (out.len == 0 or out.len > BLOCK) return error.BadRows;
        var ids: [BLOCK]i32 = undefined;
        var pos: [BLOCK]i32 = undefined;
        for (0..BLOCK) |r| {
            ids[r] = @intCast(if (r == 0) anchor else dl.MASK);
            pos[r] = @intCast(p + r);
        }
        try cuda.copy_source.enqueue(e.d, dr.o.ids, std.mem.sliceAsBytes(ids[0..]), e.stream);
        try cuda.copy_source.enqueue(e.d, dr.o.pos, std.mem.sliceAsBytes(pos[0..]), e.stream);
        try glue.embedB16(set(e), e.stream, dr.o.ids, dr.w.embed, dr.o.x, BLOCK, D, 1);
        for (dr.w.layers, 0..) |l, li| {
            try glue.rmsnorm(set(e), e.stream, dr.o.x, D, l.in_norm, dr.o.y, D, null, EPS, BLOCK, D);
            try mm.matmul(&e.m.mm, e.stream, dr.o.y, D, l.qkv.w, dr.o.qkv, dr.part, BLOCK, false, false);
            const src: cuda.qk_rows.Src = .{
                .q = dr.o.qkv, .q_ld = D + 2 * KV * HD, .q_hs = HD,
                .k = dr.o.qkv + D * 2, .k_ld = D + 2 * KV * HD, .k_hs = HD,
                .v = dr.o.qkv + (D + KV * HD) * 2, .v_ld = D + 2 * KV * HD, .v_hs = HD,
            };
            const sh: cuda.qk_rows.Shape = .{ .norms = l.q_norm, .norm_k = l.k_norm, .norms_bf16 = true, .inv = dr.w.inv, .rot = HD, .eps = EPS };
            const dst: cuda.qk_rows.Out = .{ .q = dr.o.qh, .k = dr.o.kb, .v = dr.o.vb, .q_ld = HD, .q_hs = BLOCK * HD, .kv_ld = HD, .kv_hs = BLOCK * HD };
            try dr.qk.rowsFrom(e.stream, src, .{ .h = HEADS, .hk = KV, .dim = HD }, sh, dr.o.pos, null, dst, BLOCK);
            const t: [2]u64 = .{ caches.keys(li), caches.values(li) };
            try cuda.copy_source.enqueue(e.d, dr.o.table, std.mem.sliceAsBytes(&t), e.stream);
            const lens = [1]i32{@intCast(len)};
            try cuda.copy_source.enqueue(e.d, dr.o.lens, std.mem.sliceAsBytes(&lens), e.stream);
            const shp: cuda.block_attention.Shape = .{ .h = HEADS, .hk = KV, .rows = BLOCK, .block = BLOCK, .window = WINDOW, .scale = 1.0 / @sqrt(@as(f32, HD)), .causal = true, .d = HD };
            try dr.ba.run(e.stream, dr.o.qh, dr.o.kb, dr.o.vb, dr.o.table, dr.o.lens, dr.o.att, shp);
            try mm.matmul(&e.m.mm, e.stream, dr.o.att, HEADS * HD, l.o.w, dr.o.o32, dr.part, BLOCK, true, false);
            try glue.residualAdd(set(e), e.stream, dr.o.x, dr.o.x, dr.o.o32, BLOCK, D, 1);
            try glue.rmsnorm(set(e), e.stream, dr.o.x, D, l.post_norm, dr.o.y, D, null, EPS, BLOCK, D);
            try mm.matmul(&e.m.mm, e.stream, dr.o.y, D, l.gu.w, dr.o.qkv, dr.part, BLOCK, false, false);
            try glue.swiglu(set(e), e.stream, dr.o.qkv, dr.o.y, dr.o.xs, SWIGLU_LIMIT, BLOCK, FF);
            try mm.matmul(&e.m.mm, e.stream, dr.o.y, FF, l.down.w, dr.o.d32, dr.part, BLOCK, true, false);
            try glue.residualAdd(set(e), e.stream, dr.o.x, dr.o.x, dr.o.d32, BLOCK, D, 1);
        }
        // the head over the backbone's rows, the Markov bias's own GEMM, then the chain: row 0 from the
        // anchor, row r from row r-1's pick.
        try glue.rmsnorm(set(e), e.stream, dr.o.x, D, dr.w.norm, dr.o.hn, D + RANK, null, EPS, BLOCK, D);
        try mm.matmul(&e.m.mm, e.stream, dr.o.hn, D + RANK, dr.w.lm.w, dr.o.lm, dr.part, BLOCK, true, false);
        var prev: u32 = anchor;
        for (0..out.len) |r| {
            const one: [1]i32 = .{@intCast(prev)};
            try cuda.copy_source.enqueue(e.d, dr.o.ids, std.mem.sliceAsBytes(&one), e.stream);
            try glue.embedB16(set(e), e.stream, dr.o.ids, dr.w.markov_w1, dr.o.hn + D * 2, 1, RANK, 1);
            try mm.matmul(&e.m.mm, e.stream, dr.o.hn + D * 2, D + RANK, dr.w.w2.w, dr.o.mk, dr.part, 1, true, false);
            try glue.rowsAdd2(set(e), e.stream, dr.o.lm + r * VOCAB * 4, dr.o.mk, dr.o.mk, VOCAB);
            try dr.round.argmaxF32(e.stream, dr.o.mk, dr.o.picks, 1, VOCAB, VOCAB);
            var pick = [1]u32{0};
            try cuda.memory.download(e.d, dr.o.picks, std.mem.sliceAsBytes(&pick));
            out[r] = pick[0];
            prev = pick[0];
        }
    }
};

/// The ingest and the block pass for a caller without an engine: the test's entry points.
/// `set(e)` hands the glue kernels through `&e.m.glue`, so `e` must outlive the call: these keep the
/// context in the caller's frame, which is what the engine's pointer to its own engine struct does.
pub fn ingestInto(dr: *Drafter, taps: u64, rows: usize, pos0: usize, len: usize, caches: *const Caches) !void {
    var e = engine(dr);
    return Drafter.ingest(dr, &e, taps, rows, pos0, len, caches);
}

pub fn blockInto(dr: *Drafter, caches: *const Caches, anchor: u32, p: usize, len: usize, out: []u32) !void {
    var e = engine(dr);
    return Drafter.block(dr, &e, caches, anchor, p, len, out);
}

/// A drafter's own engine-shaped context: the modules a pass reads, its stream and its driver.
pub fn engine(dr: *Drafter) CtxEngine {
    return .{ .d = dr.d, .stream = dr.stream, .m = .{ .mm = dr.mm, .glue = dr.glue, .tiled = true } };
}

/// What `ingest`/`block` touch on the engine: `e.d`, `e.stream` and `e.m` (`mm` kernels, `glue` kernels).
pub const CtxEngine = struct {
    d: *const cuda.Driver,
    stream: cuda.Stream,
    m: struct {
        mm: mm.Kernels,
        glue: glue.Kernels,
        tiled: bool = true,
    },
};

fn set(e: anytype) glue.Set {
    const packs = if (@hasField(@TypeOf(e.m), "packs")) e.m.packs else null;
    return .{ .glue = &e.m.glue, .mm = if (e.m.tiled) &e.m.mm else null, .packs = packs };
}

/// One stream's draft cache and its context start: the block pass reads keys from `from` on.
const Slot = struct { caches: ?Caches = null, from: usize = 0 };

/// The engine's Req (dflash.zig's): what a stream asks the drafter for.
pub const Req = struct { slot: u32, pos: i64, n: usize, anchor: u32, propose: bool = true, out: ?[]u32 = null };

pub const MAX_S = 8;

/// The engine-facing half: the same methods DFlash2's Drafter has, so the engine's draft path can run
/// either. `taps` hands the target forward the tap buffer the ingest reads back.
pub fn tapsOf(dr: *const Drafter, chunk: bool) @import("cuda_taps.zig").Taps {
    const t = @import("cuda_taps.zig");
    return .{
        .f = dr.tap, // df_tap6: a six-slot row
        .out = if (chunk) dr.taps_ing else dr.taps_step,
        .slots = t.dspark_slots,
        .table = &t.dspark_layers,
    };
}

pub fn restart(dr: *Drafter, i: u32, from: usize) !void {
    const s = try dr.slot(i);
    s.from = from;
}

pub fn noteVerify(dr: *Drafter, i: u32, row0: usize, rows: usize, pos0: usize, first: bool) !void {
    _ = row0;
    _ = rows;
    _ = first;
    const s = try dr.slot(i);
    s.from = pos0;
}

/// A prompt chunk on slot `i`: its rows' taps (already in taps_ing at row0..) folded into the cache.
pub fn promptSegment(dr: *Drafter, e: anytype, i: u32, start: usize, rows: usize, len: usize, row0: usize) !void {
    const s = try dr.slot(i);
    const c = try dr.cache(i);
    try dr.ingest(e, dr.taps_ing + row0 * @as(u64, TAP_ROW), rows, start, len, c);
    s.from = start;
}

pub fn prompt(dr: *Drafter, e: anytype, i: u32, start: usize, rows: usize, len: usize) !void {
    return promptSegment(dr, e, i, start, rows, len, 0);
}

/// Every stream's block in one pass (one stream at a time here), each drafting up to its `out`.
pub fn draft(dr: *Drafter, e: anytype, reqs: []const Req) !void {
    if (reqs.len == 0) return;
    if (reqs.len > MAX_S) return error.TooManyStreams;
    for (reqs) |q| {
        const c = try dr.cache(q.slot);
        const out = q.out orelse continue;
        try dr.block(e, c, q.anchor, @intCast(q.pos), slotFrom(dr, q.slot), out[0..@min(out.len, BLOCK)]);
    }
}

fn slotFrom(dr: *const Drafter, i: u32) usize {
    return if (i < dr.slots.items.len) dr.slots.items[i].from else 0;
}
