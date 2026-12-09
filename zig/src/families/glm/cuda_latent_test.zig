//! GLM's latent path launches at GLM-5.3-Flash's 512-wide rows and full GLM-5.3's 576 (cuda.mla's roped image).

const std = @import("std");
const cuda = @import("cuda");
const glue = @import("cuda_glue.zig");
const latent = @import("cuda_latent.zig");
const dsa = @import("cuda_dsa_block.zig");
const state = @import("cuda_state.zig");
const mm = @import("cuda_mm.zig");
const t = std.testing;

/// One launch as the driver saw it: function, grid, block, dynamic shared bytes and the arguments' values.
const Seen = struct { id: usize, grid: [3]u32, block: u32, shared: u32, args: [16]u64 };

/// Argument sizes (8 or 4 bytes) of the launches whose values the tests read, by fake handle.
fn sizes(id: usize) []const u8 {
    return switch (id) {
        ids.chunks_16, ids.chunks_32, mla_ids.chunks => "888888888884488",
        ids.chunks_16_fp8, ids.chunks_32_fp8 => "88888888888844",
        ids.chunks_16_fp8_paged, ids.chunks_32_fp8_paged => "8888888888884488",
        ids.chunks_16_fused, ids.chunks_32_fused => "888888884488",
        ids.chunks_16_fp8_fused, ids.chunks_32_fp8_fused => "88888888844",
        ids.chunks_16_fp8_paged_fused, ids.chunks_32_fp8_paged_fused => "8888888884488",
        ids.chunks_16_dense_fused, ids.chunks_32_dense_fused => "8888884488",
        ids.chunks_16_fp8_dense_fused, ids.chunks_32_fp8_dense_fused => "888888844",
        ids.chunks_16_fp8_paged_dense_fused, ids.chunks_32_fp8_paged_dense_fused => "88888884488",
        ids.merge => "888888844",
        ids.lat_write, ids.lat_write_fp8_paged => "8888888",
        ids.absorb_q, ids.expand_v => "888888",
        ids.latent_mma_kn, ids.latent_mma_nk => "88888844",
        mla_ids.absorb_q_192, mla_ids.absorb_q => "88888888",
        mla_ids.rope => "888888884",
        ids.rmsnorm_512, ids.rmsnorm_1536 => "88888844",
        ids.bmm_tile => "888888844",
        mm_ids.prompt => "88888844444",
        ops_ids.dsa_tokens => "88488884",
        else => "",
    };
}

const Launch = struct {
    var n: usize = 0;
    var seen: [128]Seen = undefined;
    var simulate_merges = false;

    fn run(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, shared: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
        const id = @intFromPtr(f);
        var s: Seen = .{ .id = id, .grid = .{ gx, gy, gz }, .block = bx, .shared = shared, .args = @splat(0) };
        for (sizes(id), 0..) |size, i| {
            const at = args.?[i].?;
            s.args[i] = if (size == '8') @as(*const u64, @ptrCast(@alignCast(at))).* else @as(*const u32, @ptrCast(@alignCast(at))).*;
        }
        if (simulate_merges and id == ids.merge) mergeWrites(s);
        seen[n] = s;
        n += 1;
        return 0;
    }

    fn mergeWrites(s: Seen) void {
        const rows: usize = @intCast(s.args[5]);
        const heads: usize = @intCast(s.args[6]);
        const stride = heads * latent.latent_width * 2;
        const out: [*]u8 = @ptrFromInt(s.args[3]);
        const sparse = s.args[8] != 0;
        var counts: [*]const u32 = undefined;
        if (sparse) counts = @ptrFromInt(s.args[4]);
        for (0..rows) |r| {
            if (sparse and counts[r] == 0) continue;
            @memset(out[r * stride ..][0..stride], if (sparse) 0x5a else 0xd3);
        }
    }

    /// The launches of function `id`, in order.
    fn of(id: usize, out: []Seen) []Seen {
        var k: usize = 0;
        for (seen[0..n]) |s| if (s.id == id) {
            out[k] = s;
            k += 1;
        };
        return out[0..k];
    }
};

/// Fake handles: glue's kernels 1 .. in field order, cuda.mla's from 201, glm_ops' from 301.
const ids = struct {
    const absorb_q = fieldId("absorb_q");
    const expand_v = fieldId("expand_v");
    const latent_mma_kn = fieldId("latent_mma_kn");
    const latent_mma_nk = fieldId("latent_mma_nk");
    const lat_write = fieldId("lat_write");
    const lat_write_fp8_paged = fieldId("lat_write_fp8_paged");
    const chunks_16 = fieldId("chunks_16");
    const chunks_32 = fieldId("chunks_32");
    const chunks_16_fp8 = fieldId("chunks_16_fp8");
    const chunks_32_fp8 = fieldId("chunks_32_fp8");
    const chunks_16_fp8_paged = fieldId("chunks_16_fp8_paged");
    const chunks_32_fp8_paged = fieldId("chunks_32_fp8_paged");
    const chunks_16_fused = fieldId("chunks_16_fused");
    const chunks_32_fused = fieldId("chunks_32_fused");
    const chunks_16_fp8_fused = fieldId("chunks_16_fp8_fused");
    const chunks_32_fp8_fused = fieldId("chunks_32_fp8_fused");
    const chunks_16_fp8_paged_fused = fieldId("chunks_16_fp8_paged_fused");
    const chunks_32_fp8_paged_fused = fieldId("chunks_32_fp8_paged_fused");
    const chunks_16_dense_fused = fieldId("chunks_16_dense_fused");
    const chunks_32_dense_fused = fieldId("chunks_32_dense_fused");
    const chunks_16_fp8_dense_fused = fieldId("chunks_16_fp8_dense_fused");
    const chunks_32_fp8_dense_fused = fieldId("chunks_32_fp8_dense_fused");
    const chunks_16_fp8_paged_dense_fused = fieldId("chunks_16_fp8_paged_dense_fused");
    const chunks_32_fp8_paged_dense_fused = fieldId("chunks_32_fp8_paged_dense_fused");
    const merge = fieldId("merge");
    const rmsnorm_512 = fieldId("rmsnorm_512");
    const rmsnorm_1536 = fieldId("rmsnorm_1536");
    const bmm_tile = fieldId("bmm_tile");
};
const mla_ids = struct {
    const chunks = 201;
    const absorb_q = 204;
    const absorb_q_192 = 205;
    const rope = 207;
};
const ops_ids = struct {
    const dsa_tokens = 301;
};
const mm_ids = struct {
    const prompt = 401;
};
const mla_fields = .{ "chunks_fn", "chunks_split_fn", "merge_part_fn", "absorb_q_fn", "absorb_q_192_fn", "expand_v_fn", "rope_fn", "gate_fn" };

fn fieldId(comptime name: []const u8) usize {
    inline for (@typeInfo(glue.Kernels).@"struct".field_names, 1..) |f, i| if (comptime std.mem.eql(u8, f, name)) return i;
    unreachable;
}

const Ops = struct {
    fn function(out: *cuda.abi.Function, _: cuda.abi.Module, name: [*:0]const u8) callconv(.c) c_int {
        out.* = @ptrFromInt(if (std.mem.eql(u8, std.mem.span(name), "tf_glm_dsa_tokens")) @as(usize, ops_ids.dsa_tokens) else 302);
        return 0;
    }
};

const Fakes = struct {
    d: cuda.Driver,
    ks: glue.Kernels,
    m: cuda.mla.Mla,

    fn init(f: *Fakes) void {
        f.d = undefined;
        f.d.api.cuLaunchKernel = Launch.run;
        f.d.api.cuLaunchKernelEx = @import("cuda_pdl.zig").forwardEx(Launch.run);
        f.d.api.cuModuleGetFunction = Ops.function;
        inline for (@typeInfo(glue.Kernels).@"struct".field_names, 1..) |name, i| @field(f.ks, name) = .{ .d = &f.d, .handle = @ptrFromInt(i) };
        f.m = undefined;
        inline for (mla_fields, 201..) |name, i| @field(f.m, name) = .{ .d = &f.d, .handle = @ptrFromInt(i) };
        Launch.n = 0;
    }

    fn stream(f: *Fakes) cuda.Stream {
        return .{ .d = &f.d, .handle = null };
    }
};

fn args16(vals: []const u64) [16]u64 {
    var a: [16]u64 = @splat(0);
    @memcpy(a[0..vals.len], vals);
    return a;
}

const p: latent.Partials = .{ .po = 0x1000, .pm = 0x2000, .pl = 0x3000 };
const flash_ps: u64 = 13056 * 512; // GLM-5.3-Flash's page: 12 caches
const full_ps: u64 = 79 * 1408 * 512 + 4096; // full GLM-5.3's: 79 caches, padded to whole 576-wide rows

test "GLM latent: GLM-5.3-Flash's absorb, chunks and merge keep their kernels, grids, smem and arguments" {
    var f: Fakes = undefined;
    f.init();
    const set: glue.Set = .{ .glue = &f.ks };
    try latent.absorbQ(set, f.stream(), 0x10, 0x20, 0x30, 100, 32, 256, 0, 512);
    try t.expectEqual(Seen{ .id = ids.absorb_q, .grid = .{ 32, 16, 2 }, .block = 128, .shared = 0, .args = args16(&.{ 0x10, 0x20, 0x30, 100, 32, 64 }) }, Launch.seen[0]);
    try t.expectError(error.LatentShape, latent.absorbQ(set, f.stream(), 0x10, 0x20, 0x30, 3, 32, 192, 0, 512));
    for ([_]usize{ 16, 32 }, [_]usize{ ids.chunks_16, ids.chunks_32 }, [_]u32{ glue.chunksSmem(16), glue.chunksSmem(32) }) |hb, id, smem| {
        Launch.n = 0;
        try latent.attentionFormat(set, f.stream(), 0x40, 0x50, 0, .{ .pt = 0x60, .ps = flash_ps }, 0x70, p, 0x80, 0x90, 3, 32, 512, 2, 0.0625, hb);
        try t.expectEqual(@as(usize, 2), Launch.n);
        const c = Launch.seen[0];
        try t.expectEqual(id, c.id);
        try t.expectEqual([3]u32{ 3, @intCast(32 / hb), 2 }, c.grid);
        try t.expectEqual(smem, c.shared);
        try t.expectEqualSlices(u64, &.{ 0x40, 0x50, 0x70, 0, 0, 0x1000, 0x2000, 0x3000, 3, 32, 0, @as(u32, @bitCast(@as(f32, 0.0625))), 0, 0x60, flash_ps }, c.args[0..15]);
        try t.expectEqual(Seen{ .id = ids.merge, .grid = .{ 3, 32, 1 }, .block = 128, .shared = 0, .args = args16(&.{ 0x1000, 0x2000, 0x3000, 0x80, 0x90, 3, 32, 2, 0 }) }, Launch.seen[1]);
    }
    Launch.n = 0;
    try latent.sparseAttention(set, f.stream(), 0x40, 0x50, .{}, 0xa0, 0xb0, 2051, p, 0x80, 64, 32, 512, 0.0625);
    try t.expectEqual(ids.chunks_32, Launch.seen[0].id); // 64 rows: 32 heads a block
    try t.expectEqual([3]u32{ 64, 1, 5 }, Launch.seen[0].grid);
    try t.expectEqual(@as(u64, 1), Launch.seen[0].args[12]);
}

test "GLM latent: full GLM-5.3's 576-wide rows take cuda.mla's absorb_q_192 and 16-head roped tiles, the same merge" {
    var f: Fakes = undefined;
    f.init();
    const set: glue.Set = .{ .glue = &f.ks, .mla = &f.m };
    try latent.absorbQ(set, f.stream(), 0x10, 0x20, 0x30, 3, 22, 192, 64, 512);
    try t.expectEqual(Seen{ .id = mla_ids.absorb_q_192, .grid = .{ 22, 16, 1 }, .block = 128, .shared = 0, .args = args16(&.{ 0x10, 0x20, 0x30, 3, 22, 3, 256, 576 }) }, Launch.seen[0]);
    try t.expectEqual(@as(usize, 1), Launch.n);
    Launch.n = 0;
    try latent.attentionFormat(set, f.stream(), 0x40, 0x50, 0, .{ .pt = 0x60, .ps = full_ps }, 0x70, p, 0x80, 0x90, 3, 22, latent.roped_row, 2, 0.0625, 16);
    try t.expectEqual(@as(usize, 2), Launch.n);
    const c = Launch.seen[0];
    try t.expectEqual(@as(usize, mla_ids.chunks), c.id);
    try t.expectEqual([3]u32{ 3, 2, 2 }, c.grid); // 22 heads: two blocks of 16, the second guarded past 22
    try t.expectEqual(@as(u32, 256), c.block);
    try t.expectEqual(cuda.mla.chunksSmem(16), c.shared);
    try t.expectEqualSlices(u64, &.{ 0x40, 0x50, 0x70, 0, 0, 0x1000, 0x2000, 0x3000, 3, 22, 0, @as(u32, @bitCast(@as(f32, 0.0625))), 0, 0x60, full_ps }, c.args[0..15]);
    try t.expectEqual(Seen{ .id = ids.merge, .grid = .{ 3, 22, 1 }, .block = 128, .shared = 0, .args = args16(&.{ 0x1000, 0x2000, 0x3000, 0x80, 0x90, 3, 22, 2, 0 }) }, Launch.seen[1]);
    Launch.n = 0;
    try latent.sparseAttention(set, f.stream(), 0x40, 0x50, .{ .pt = 0x60, .ps = full_ps, .page_rows = full_ps / 1152 }, 0xa0, 0xb0, 2048, p, 0x80, 64, 22, latent.roped_row, 0.0625);
    const s = Launch.seen[0];
    try t.expectEqual(@as(usize, mla_ids.chunks), s.id); // 64 rows still 16 heads a block
    try t.expectEqual([3]u32{ 64, 2, 4 }, s.grid);
    try t.expectEqualSlices(u64, &.{ 0, 0xa0, 0xb0, 0x1000, 0x2000, 0x3000, 64, 22, 2048, @as(u32, @bitCast(@as(f32, 0.0625))), 1, 0x60, full_ps }, s.args[2..15]);
    try t.expectEqual(@as(u64, 1), Launch.seen[1].args[8]); // the merge skips count-0 rows
    Launch.n = 0;
    try t.expectError(error.HeadBlock, latent.attentionFormat(set, f.stream(), 0x40, 0x50, 0, .{}, 0x70, p, 0x80, 0x90, 64, 22, latent.roped_row, 1, 0.0625, 32));
    try t.expectError(error.LatentShape, latent.attentionFormat(set, f.stream(), 0x40, 0x50, 0x55, .{}, 0x70, p, 0x80, 0x90, 3, 22, latent.roped_row, 1, 0.0625, 16));
    try t.expectError(error.LatentShape, latent.attentionFormat(set, f.stream(), 0x40, 0x50, 0, .{}, 0x70, p, 0x80, 0x90, 3, 22, 544, 1, 0.0625, 16));
    const flash_set: glue.Set = .{ .glue = &f.ks };
    try t.expectError(error.NoRopedKernels, latent.absorbQ(flash_set, f.stream(), 0x10, 0x20, 0x30, 3, 22, 192, 64, 512));
    try t.expectError(error.NoRopedKernels, latent.sparseAttention(flash_set, f.stream(), 0x40, 0x50, .{}, 0xa0, 0xb0, 2048, p, 0x80, 3, 22, latent.roped_row, 0.0625));
    try t.expectError(error.LatentShape, latent.absorbQ(set, f.stream(), 0x10, 0x20, 0x30, 3, 22, 256, 64, 512));
    try t.expectEqual(@as(usize, 0), Launch.n);
}

test "GLM latent: roped rows keep 16 heads a block, as 32 would take 113,408 bytes of smem, past sm_86..121's 99 KiB" {
    try t.expectEqual(@as(usize, 32), latent.headBlockFor(64, 512));
    try t.expectEqual(@as(usize, 16), latent.headBlockFor(8, 512));
    try t.expectEqual(@as(usize, 16), latent.headBlockFor(64, latent.roped_row));
    const wide32: u32 = (32 * 576 + 2 * 32 * 576 + 32 * 32) * 2 + (32 * 4 + 2 * 32) * 4; // common/mla.cuh's wide_smem<32, 64>()
    try t.expectEqual(@as(u32, 113_408), wide32);
    try t.expect(wide32 > 101_376 and cuda.mla.chunksSmem(16) <= 101_376);
}

/// A rank's DSA layer at either shape, its indexer at GLM-5.3-Flash's pools of 4 or full GLM-5.3's every key.
fn layer(full: bool) dsa.Layer {
    return .{ .proj = .{ .bf16 = 0 }, .q_norm = 0, .kv_norm = 0, .q_b = .{ .bf16 = 0 }, .wk = 0x11_0000, .wv = 0x12_0000, .o = .{ .bf16 = 0 }, .index = .{ .kw = .{ .bf16 = 0 }, .gate = 0, .ln_w = 0, .ln_b = 0, .ape = 0, .qb = .{ .bf16 = 0 }, .heads = 32, .d = 128, .geom = if (full) .{ .pool = 1, .topk = 2048 } else .{} }, .heads = if (full) 22 else 32, .qk = if (full) 192 else 256, .dv = 256, .lw = 512, .q_lora = if (full) 2048 else 1536, .dims = 6144, .eps = 1e-5, .dense_limit = 1 << 20, .rope = if (full) 64 else 0, .rope_inv = if (full) 0x13_0000 else 0 };
}

fn scratch() dsa.Scratch {
    var s = std.mem.zeroes(dsa.Scratch);
    s.dp = 0x100_0000;
    s.lat = 0x200_0000;
    s.q = 0x300_0000;
    s.qa = 0x400_0000;
    s.ol = 0x500_0000;
    s.tokens = 0x600_0000;
    s.counts = 0x610_0000;
    s.partials = .{ .po = 0x700_0000, .pm = 0x710_0000, .pl = 0x720_0000 };
    s.dummy = 0x730_0000;
    return s;
}

test "GLM DSA block: a window's rows from r0 rope full GLM-5.3's keys and queries at 576 wide, GLM-5.3-Flash's none" {
    var f: Fakes = undefined;
    const r0 = 2;
    const s = scratch();
    var got: [8]Seen = undefined;
    for ([_]bool{ false, true }) |full| {
        f.init();
        const k: dsa.Kernels = .{ .set = .{ .glue = &f.ks, .mla = if (full) &f.m else null }, .ops = .{ .d = &f.d, .handle = null } };
        const l = layer(full);
        const c: dsa.Caches = .{ .lc = 0x800_0000, .ik = 0x810_0000, .ig = 0x820_0000, .pk = 0x830_0000, .pk_rows = 4098, .pt = 0x840_0000, .ps = if (full) full_ps else flash_ps };
        try dsa.attend(k, f.stream(), l, c, s, r0, 3, 0x850_0000, 5, 1, 3);
        const row: u64 = if (full) 576 else 512;
        const heads: u64 = l.heads;
        try t.expectEqualSlices(u64, &.{ s.lat + r0 * row * 2, row, c.lc, 0x850_0000, row, c.pt, c.ps }, Launch.of(ids.lat_write, &got)[0].args[0..7]);
        const ropes = Launch.of(mla_ids.rope, &got);
        try t.expectEqual(@as(usize, if (full) 2 else 0), ropes.len);
        if (full) {
            const one: u64 = @as(u32, @bitCast(@as(f32, 1)));
            const width: u64 = 2048 + 576; // dp: [q_a | kv_a] after the norms' reads, k_pe at 2048 + 512
            try t.expectEqual([3]u32{ 3, 1, 1 }, ropes[0].grid);
            try t.expectEqualSlices(u64, &.{ s.dp + r0 * width * 2 + (2048 + 512) * 2, width, 0, s.lat + r0 * 576 * 2 + 512 * 2, 576, 0, 0x850_0000, 0x13_0000, one }, ropes[0].args[0..9]);
            try t.expectEqual([3]u32{ 3, 22, 1 }, ropes[1].grid);
            try t.expectEqual(@as(u32, 32), ropes[1].block);
            try t.expectEqualSlices(u64, &.{ s.q + r0 * 22 * 256 * 2 + 192 * 2, 22 * 256, 256, s.qa + r0 * 22 * 576 * 2 + 512 * 2, 22 * 576, 576, 0x850_0000, 0x13_0000, one }, ropes[1].args[0..9]);
            try t.expect(Launch.seen[0].id == mla_ids.rope); // the key's rope before its write
        }
        const chunk = Launch.of(if (full) mla_ids.chunks else ids.chunks_16, &got)[0];
        try t.expectEqual([3]u32{ 3, @intCast((heads + 15) / 16), 1 }, chunk.grid);
        try t.expectEqualSlices(u64, &.{ s.qa + r0 * heads * row * 2, c.lc }, chunk.args[0..2]);
        try t.expectEqual(@as(u64, @as(u32, @bitCast(@as(f32, 0.0625)))), chunk.args[11]); // 1 / sqrt(256) both
        try t.expectEqual(s.ol + r0 * heads * 512 * 2, Launch.of(ids.merge, &got)[0].args[3]);
    }
    var l = layer(true);
    l.rope_inv = 0;
    f.init();
    const k: dsa.Kernels = .{ .set = .{ .glue = &f.ks, .mla = &f.m }, .ops = .{ .d = &f.d, .handle = null } };
    try t.expectError(error.NoRopeFreqs, dsa.attend(k, f.stream(), l, .{ .lc = 0, .ik = 0, .ig = 0, .pk = 0, .pk_rows = 0 }, s, 0, 3, 0x850_0000, 5, 1, 3));
}

test "prefill exact: E3 boundary dense prefix keeps the full chunk's head block" {
    var f: Fakes = undefined;
    f.init();
    const k: dsa.Kernels = .{ .set = .{ .glue = &f.ks }, .ops = .{ .d = &f.d, .handle = null } };
    var l = layer(false);
    l.dense_limit = 2051;
    l.heads = 1;
    const rows = 2048;
    const stride = l.heads * latent.latent_width * 2;
    const c: dsa.Caches = .{ .lc = 0x800_0000, .ik = 0x810_0000, .ig = 0x820_0000, .pk = 0x830_0000, .pk_rows = 4098, .pt = 0x840_0000, .ps = flash_ps };
    var s = scratch();
    var counts: [rows]u32 = @splat(1);
    @memset(counts[0..3], 0);
    const got = try t.allocator.alloc(u8, rows * stride);
    defer t.allocator.free(got);
    const want = try t.allocator.alloc(u8, rows * stride);
    defer t.allocator.free(want);
    @memset(got, 0xa5);
    @memset(want, 0xd3);
    @memset(want[3 * stride ..], 0x5a);
    s.counts = @intFromPtr(&counts);
    s.ol = @intFromPtr(got.ptr);
    Launch.simulate_merges = true;
    defer Launch.simulate_merges = false;
    try dsa.attend(k, f.stream(), l, c, s, 0, rows, 0x850_0000, 2048, 8, 512);

    var cb: [8]Seen = undefined;
    const chunks = Launch.of(ids.chunks_32, &cb);
    try t.expectEqual(@as(usize, 2), chunks.len);
    try t.expectEqual([3]u32{ 3, 1, 8 }, chunks[0].grid);
    try t.expectEqualSlices(u64, &.{ s.qa, c.lc, 0x850_0000, 0, 0, s.partials.po, s.partials.pm, s.partials.pl, 3, 1, 0, @as(u32, @bitCast(@as(f32, 0.0625))), 0, c.pt, c.ps }, chunks[0].args[0..15]);
    try t.expectEqual([3]u32{ 2048, 1, 5 }, chunks[1].grid);
    try t.expectEqual(@as(u64, 2048), chunks[1].args[8]);
    try t.expectEqual(s.counts, chunks[1].args[4]);
    try t.expectEqual(@as(u64, 1), chunks[1].args[12]);
    var mb: [8]Seen = undefined;
    const merges = Launch.of(ids.merge, &mb);
    try t.expectEqual(@as(usize, 2), merges.len);
    try t.expectEqual([3]u32{ 3, 1, 1 }, merges[0].grid);
    try t.expectEqualSlices(u64, &.{ s.partials.po, s.partials.pm, s.partials.pl, s.ol, s.dummy, 3, 1, 8, 0 }, merges[0].args[0..9]);
    try t.expectEqual([3]u32{ 2048, 1, 1 }, merges[1].grid);
    try t.expectEqualSlices(u64, &.{ s.partials.po, s.partials.pm, s.partials.pl, s.ol, s.counts, 2048, 1, 5, 1 }, merges[1].args[0..9]);
    try t.expectEqualSlices(u8, want, got); // count-zero rows retain dense bytes; every other row is sparse-overwritten
}

test "GLM DSA block: token lists resolve pages to 576-wide rows on full GLM-5.3's padded page, Flash's 6,528 rows" {
    for ([_]bool{ false, true }) |full| {
        var f: Fakes = undefined;
        f.init();
        var got: [8]Seen = undefined;
        const k: dsa.Kernels = .{ .set = .{ .glue = &f.ks, .mla = if (full) &f.m else null }, .ops = .{ .d = &f.d, .handle = null } };
        var l = layer(full);
        l.dense_limit = 1; // every row sparse
        const c: dsa.Caches = .{ .lc = 0x800_0000, .ik = 0x810_0000, .ig = 0x820_0000, .pk = 0x830_0000, .pk_rows = 4098, .pt = 0x840_0000, .ps = if (full) full_ps else flash_ps };
        try dsa.attend(k, f.stream(), l, c, scratch(), 0, 3, 0x850_0000, 4096, 1, 3);
        try t.expectEqual(@as(u64, if (full) 49_440 else 6_528), Launch.of(ops_ids.dsa_tokens, &got)[0].args[6]);
        const chunk = Launch.of(if (full) mla_ids.chunks else ids.chunks_16, &got)[0];
        try t.expectEqual(@as(u32, if (full) 4 else 5), chunk.grid[2]); // 2,048 or 2,051 tokens a row
        try t.expectEqual(@as(u64, 1), chunk.args[12]);
    }
    const flash = state.Shape.of(&@import("config.zig").Config{}, 12);
    const full = state.Shape.of(&@import("config.zig").Config{ .rope = 64, .kpool = 1 }, 79);
    try t.expectEqual(flash_ps, flash.pageBytes());
    try t.expectEqual(full_ps, full.pageBytes());
}

fn poisonQueries(s: *dsa.Scratch) void {
    s.qr = 0xdead_1000;
    s.q = 0xdead_2000;
    s.qa = 0xdead_3000;
    s.qi = 0xdead_4000;
}

fn expectNoQueryReads(s: dsa.Scratch) !void {
    for (Launch.seen[0..Launch.n]) |seen| for (seen.args) |arg| {
        try t.expect(arg != s.qr and arg != s.q and arg != s.qa and arg != s.qi);
    };
}

test "prefill exact: E4 keys-only commit slices only safe KV and never reads poisoned queries" {
    var f: Fakes = undefined;
    var mk: mm.Kernels = undefined;
    var l = layer(false);
    l.dense_limit = 1;
    l.proj = .{ .bf16 = 0x900_0000 };
    l.q_b = .{ .bf16 = 0x910_0000 };
    l.index.kw = .{ .bf16 = 0x920_0000 };
    l.index.qb = .{ .bf16 = 0x930_0000 };
    const c: dsa.Caches = .{ .lc = 0x800_0000, .ik = 0x810_0000, .ig = 0x820_0000, .pk = 0x830_0000, .pk_rows = 4098, .pt = 0x840_0000, .ps = flash_ps };
    const x = 0xa00_0000;
    const rows = 128;
    var s = scratch();
    poisonQueries(&s);

    f.init();
    mk.prompt = .{ .d = &f.d, .handle = @ptrFromInt(mm_ids.prompt) };
    mk.prompt_fixed_k = false;
    mk.pdl = false;
    const kt: dsa.Kernels = .{ .set = .{ .glue = &f.ks, .mm = &mk, .prompt = true }, .ops = .{ .d = &f.d, .handle = null } };
    try dsa.commit(kt, f.stream(), l, c, s, x, l.dims, rows, 0x850_0000, 4096);
    try expectNoQueryReads(s);
    var mb: [8]Seen = undefined;
    const compact = Launch.of(mm_ids.prompt, &mb);
    try t.expectEqual(@as(usize, 2), compact.len);
    try t.expectEqual([3]u32{ 1, 8, 1 }, compact[0].grid);
    try t.expectEqualSlices(u64, &.{ x, l.dims, l.proj.bf16 + l.q_lora * l.dims * 2, 0, s.dp, s.mm_part, 0, rows, l.row(), l.dims, 1 }, compact[0].args[0..11]);
    try t.expectEqual(l.index.kw.bf16, compact[1].args[2]);
    const kv_norm = Launch.of(ids.rmsnorm_512, &mb);
    try t.expectEqual(@as(usize, 1), kv_norm.len);
    try t.expectEqualSlices(u64, &.{ s.dp, l.row(), l.kv_norm, s.lat, l.row(), s.xs_lat }, kv_norm[0].args[0..6]);
    try t.expectEqual(@as(usize, 0), Launch.of(ids.rmsnorm_1536, &mb).len);
    try t.expectEqual(@as(usize, 0), Launch.of(ids.absorb_q, &mb).len);

    f.init();
    const ku: dsa.Kernels = .{ .set = .{ .glue = &f.ks }, .ops = .{ .d = &f.d, .handle = null } };
    try dsa.commit(ku, f.stream(), l, c, s, x, l.dims, rows, 0x850_0000, 4096);
    try expectNoQueryReads(s);
    const full = Launch.of(ids.bmm_tile, &mb);
    try t.expectEqual(@as(usize, 2), full.len);
    try t.expectEqual(l.proj.bf16, full[0].args[1]);
    try t.expectEqualSlices(u64, &.{ s.dp, rows, l.dims, l.q_lora + l.row(), l.dims }, full[0].args[2..7]);
    const wide_norm = Launch.of(ids.rmsnorm_512, &mb);
    try t.expectEqual(@as(usize, 1), wide_norm.len);
    try t.expectEqualSlices(u64, &.{ s.dp + l.q_lora * 2, l.q_lora + l.row(), l.kv_norm, s.lat, l.row(), s.xs_lat }, wide_norm[0].args[0..6]);
    try t.expectEqual(@as(usize, 0), Launch.of(ids.rmsnorm_1536, &mb).len);
    try t.expectEqual(@as(usize, 0), Launch.of(ids.absorb_q, &mb).len);
}

test "GLM latent: TF_GLM_ABSORB_MMA routes prompt >=64 aligned absorb_q/expand_v to latent_mma and keeps SIMT otherwise" {
    var f: Fakes = undefined;
    // Default off (absorb_mma = false) keeps SIMT even for large prompt passes.
    f.init();
    const simt_prompt: glue.Set = .{ .glue = &f.ks, .prompt = true, .absorb_mma = false };
    try latent.absorbQ(simt_prompt, f.stream(), 0x10, 0x20, 0x30, 100, 32, 256, 0, 512);
    try latent.expandV(simt_prompt, f.stream(), 0x10, 0x20, 0x30, 100, 32, 256, 512);
    try t.expectEqual(Seen{ .id = ids.absorb_q, .grid = .{ 32, 16, 2 }, .block = 128, .shared = 0, .args = args16(&.{ 0x10, 0x20, 0x30, 100, 32, 64 }) }, Launch.seen[0]);
    try t.expectEqual(Seen{ .id = ids.expand_v, .grid = .{ 32, 16, 2 }, .block = 128, .shared = 0, .args = args16(&.{ 0x10, 0x20, 0x30, 100, 32, 64 }) }, Launch.seen[1]);

    // Decode (prompt = false) keeps SIMT even when absorb_mma = true.
    f.init();
    const mma_decode: glue.Set = .{ .glue = &f.ks, .prompt = false, .absorb_mma = true };
    try latent.absorbQ(mma_decode, f.stream(), 0x10, 0x20, 0x30, 100, 32, 256, 0, 512);
    try latent.expandV(mma_decode, f.stream(), 0x10, 0x20, 0x30, 100, 32, 256, 512);
    try t.expectEqual(ids.absorb_q, Launch.seen[0].id);
    try t.expectEqual(ids.expand_v, Launch.seen[1].id);

    // Short prompt (< prompt_rows = 64) or unaligned pointers fall back to SIMT.
    f.init();
    const mma_prompt: glue.Set = .{ .glue = &f.ks, .mla = &f.m, .prompt = true, .absorb_mma = true };
    try latent.absorbQ(mma_prompt, f.stream(), 0x10, 0x20, 0x30, 63, 32, 256, 0, 512);
    try latent.expandV(mma_prompt, f.stream(), 0x10, 0x20, 0x30, 63, 32, 256, 512);
    try latent.absorbQ(mma_prompt, f.stream(), 0x12, 0x20, 0x30, 128, 32, 256, 0, 512);
    try latent.expandV(mma_prompt, f.stream(), 0x10, 0x22, 0x30, 128, 32, 256, 512);
    try t.expectEqual(ids.absorb_q, Launch.seen[0].id);
    try t.expectEqual(ids.expand_v, Launch.seen[1].id);
    try t.expectEqual(ids.absorb_q, Launch.seen[2].id);
    try t.expectEqual(ids.expand_v, Launch.seen[3].id);

    // Prompt >= 64 aligned routes to tensor-core latent_mma_kn / latent_mma_nk.
    f.init();
    try latent.absorbQ(mma_prompt, f.stream(), 0x10, 0x20, 0x30, 200, 32, 256, 0, 512);
    try latent.expandV(mma_prompt, f.stream(), 0x10, 0x20, 0x30, 200, 32, 256, 512);
    try t.expectEqual(Seen{ .id = ids.latent_mma_kn, .grid = .{ 4, 2, 32 }, .block = 256, .shared = glue.latent_mma_smem[0], .args = args16(&.{ 0x10, 32 * 256, 0x20, 0x30, 32 * 512, 200, 512, 256 }) }, Launch.seen[0]);
    try t.expectEqual(Seen{ .id = ids.latent_mma_nk, .grid = .{ 2, 2, 32 }, .block = 256, .shared = glue.latent_mma_smem[1], .args = args16(&.{ 0x10, 32 * 512, 0x20, 0x30, 32 * 256, 200, 256, 512 }) }, Launch.seen[1]);
    // Full GLM-5.3 roped absorb_q (rd = 64) still takes cuda.mla.
    try latent.absorbQ(mma_prompt, f.stream(), 0x10, 0x20, 0x30, 128, 22, 192, 64, 512);
    try t.expectEqual(@as(usize, mla_ids.absorb_q_192), Launch.seen[2].id);
}

fn bf16FromF32(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    return @truncate((bits +% (0x7fff + lsb)) >> 16);
}

fn f32FromBf16(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// CPU mirror of tf_glm_absorb_q's exact FP32 reduction order for one (r, h, n) dot over K = 256.
fn simtAbsorbQDot(q: *const [256]u16, w: *const [256]u16) u16 {
    var s: [32]f32 = undefined;
    for (0..32) |k0| {
        var a: f32 = f32FromBf16(w[k0 + 32]) * f32FromBf16(q[k0 + 32]);
        a = @mulAdd(f32, f32FromBf16(w[k0]), f32FromBf16(q[k0]), a);
        for (2..8) |rep| a = @mulAdd(f32, f32FromBf16(w[k0 + 32 * rep]), f32FromBf16(q[k0 + 32 * rep]), a);
        s[k0] = a;
    }
    var warp_sum: [4]f32 = undefined;
    for (0..4) |warp| {
        const b = warp * 8;
        const p0 = s[b + 0] + s[b + 4];
        const p1 = s[b + 1] + s[b + 5];
        const p2 = s[b + 2] + s[b + 6];
        const p3 = s[b + 3] + s[b + 7];
        warp_sum[warp] = (p0 + p2) + (p1 + p3);
    }
    return bf16FromF32((warp_sum[0] + warp_sum[2]) + (warp_sum[1] + warp_sum[3]));
}

/// CPU mirror of tf_glm_expand_v's exact FP32 reduction order for one (r, h, n) dot over K = 512.
fn simtExpandVDot(o: *const [512]u16, w: *const [512]u16) u16 {
    var half: [2]f32 = undefined;
    for (0..2) |h| {
        var lanes: [32]f32 = undefined;
        for (0..32) |lane| {
            const kb = h * 256 + lane * 8;
            var a: f32 = f32FromBf16(w[kb + 1]) * f32FromBf16(o[kb + 1]);
            a = @mulAdd(f32, f32FromBf16(w[kb]), f32FromBf16(o[kb]), a);
            for (2..8) |j| a = @mulAdd(f32, f32FromBf16(w[kb + j]), f32FromBf16(o[kb + j]), a);
            lanes[lane] = a;
        }
        var stride: usize = 16;
        while (stride > 0) : (stride >>= 1) {
            for (0..stride) |i| lanes[i] = lanes[i] + lanes[i + stride];
        }
        half[h] = lanes[0];
    }
    return bf16FromF32(half[0] + half[1]);
}

/// Model of mma.sync.aligned.m16n8k16 linear K-chaining with exact-within-k16-tile multi-term dot accumulation.
fn mmaK16Dot(comptime K: usize, x: *const [K]u16, w: *const [K]u16) u16 {
    var acc: f32 = 0.0;
    var k0: usize = 0;
    while (k0 < K) : (k0 += 16) {
        var tile_sum: f64 = @floatCast(acc);
        for (0..16) |i| {
            tile_sum += @as(f64, @floatCast(f32FromBf16(x[k0 + i]))) * @as(f64, @floatCast(f32FromBf16(w[k0 + i])));
        }
        acc = @floatCast(tile_sum);
    }
    return bf16FromF32(acc);
}

test "GLM latent: CPU model verifies SIMT exactness on simple inputs and proves MMA divergence on exact BF16 inputs" {
    const one = bf16FromF32(1.0);
    const big = bf16FromF32(16777216.0); // 2^24, exact in BF16
    const neg_big = bf16FromF32(-16777216.0); // -2^24, exact in BF16

    // Sanity: exact small sums match identically.
    var q_ok: [256]u16 = @splat(one);
    var w_ok: [256]u16 = @splat(one);
    try t.expectEqual(bf16FromF32(256.0), simtAbsorbQDot(&q_ok, &w_ok));
    try t.expectEqual(bf16FromF32(256.0), mmaK16Dot(256, &q_ok, &w_ok));

    var o_ok: [512]u16 = @splat(one);
    var v_ok: [512]u16 = @splat(one);
    try t.expectEqual(bf16FromF32(512.0), simtExpandVDot(&o_ok, &v_ok));
    try t.expectEqual(bf16FromF32(512.0), mmaK16Dot(512, &o_ok, &v_ok));

    // Counterexample for expand_v (K = 512): within the first 8-element SIMT leaf (k = 0..7, all in one k=16 MMA tile),
    // SIMT computes fma_rn(-2^24, 1, fma_rn(1, 1, 2^24)) = fma_rn(-2^24, 1, 2^24) = 0.0 (1.0 absorbed by 24-bit RN),
    // whereas fused k=16 MMA preserves 1.0 in its wider internal accumulator and yields 1.0.
    var o_ce: [512]u16 = @splat(0);
    var v_ce: [512]u16 = @splat(0);
    o_ce[0] = one;
    o_ce[1] = one;
    o_ce[2] = one;
    v_ce[0] = one;
    v_ce[1] = big;
    v_ce[2] = neg_big;
    try t.expectEqual(bf16FromF32(0.0), simtExpandVDot(&o_ce, &v_ce));
    try t.expectEqual(bf16FromF32(1.0), mmaK16Dot(512, &o_ce, &v_ce));

    // Counterexample for absorb_q (K = 256): within k0 = 0's strided SIMT leaf (k = 0, 32, 64),
    // SIMT computes fma_rn(-2^24, 1, fma_rn(1, 1, 2^24)) = 0.0, whereas linear k=16 MMA accumulates
    // k=0 -> 1.0, k=32 -> 2^24 (absorbs 1.0), k=64 -> 0.0; flipping order to k=0: 2^24, k=1: -2^24, k=2: 1.0
    // puts all three in different SIMT leaves (k0=0,1,2) reduced by XOR butterfly: ((2^24 + 0) + (1.0 + 0)) + (-2^24) = 0.0,
    // while k=16 MMA cancels 2^24 and -2^24 inside the first k=16 tile to give 1.0.
    var q_ce: [256]u16 = @splat(0);
    var w_ce: [256]u16 = @splat(0);
    q_ce[0] = one;
    q_ce[1] = one;
    q_ce[2] = one;
    w_ce[0] = big;
    w_ce[1] = neg_big;
    w_ce[2] = one;
    try t.expectEqual(bf16FromF32(0.0), simtAbsorbQDot(&q_ce, &w_ce));
    try t.expectEqual(bf16FromF32(1.0), mmaK16Dot(256, &q_ce, &w_ce));
}

test "GLM latent: TF_GLM_MLA_FUSED gates fused sparse MLA to lw=512 prompts past partial_rows and preserves non-fused paths" {
    var f: Fakes = undefined;
    const scale: f32 = 0.0625;
    const scale_u: u64 = @as(u32, @bitCast(scale));
    const dense_only: latent.Partials = .{ .po = 0x1000, .pm = 0x2000, .pl = 0x3000, .rows = 6656 };
    const small_p: latent.Partials = .{ .po = 0x1000, .pm = 0x2000, .pl = 0x3000, .rows = 100 };

    // Default off (mla_fused = false): keeps non-fused chunks_32 + merge and guards against partials overflow.
    f.init();
    const off_prompt: glue.Set = .{ .glue = &f.ks, .prompt = true, .mla_fused = false };
    try t.expect(!latent.fuses(off_prompt, dense_only, 5, 4096, 512));
    try latent.sparseAttention(off_prompt, f.stream(), 0x40, 0x50, .{}, 0xa0, 0xb0, 2051, p, 0x80, 4096, 32, 512, scale);
    try t.expectEqual(@as(usize, 2), Launch.n);
    try t.expectEqual(ids.chunks_32, Launch.seen[0].id);
    try t.expectEqual(ids.merge, Launch.seen[1].id);
    try t.expectError(error.PartialsOverflow, latent.sparseAttention(off_prompt, f.stream(), 0x40, 0x50, .{}, 0xa0, 0xb0, 2051, dense_only, 0x80, 4096, 32, 512, scale));

    // Decode (prompt = false) never fuses even when mla_fused = true.
    f.init();
    const fused_decode: glue.Set = .{ .glue = &f.ks, .prompt = false, .mla_fused = true };
    try t.expect(!latent.fuses(fused_decode, small_p, 5, 32, 512));
    try latent.sparseAttention(fused_decode, f.stream(), 0x40, 0x50, .{}, 0xa0, 0xb0, 2051, p, 0x80, 32, 32, 512, scale);
    try t.expectEqual(@as(usize, 2), Launch.n);
    try t.expectEqual(ids.chunks_16, Launch.seen[0].id);
    try t.expectEqual(ids.merge, Launch.seen[1].id);

    // Full GLM-5.3 (lw = 576) never fuses even when mla_fused = true and prompt = true.
    f.init();
    const fused_prompt: glue.Set = .{ .glue = &f.ks, .mla = &f.m, .prompt = true, .mla_fused = true };
    try t.expect(!latent.fuses(fused_prompt, dense_only, 4, 4096, latent.roped_row));
    try latent.sparseAttention(fused_prompt, f.stream(), 0x40, 0x50, .{}, 0xa0, 0xb0, 2048, p, 0x80, 64, 22, latent.roped_row, scale);
    try t.expectEqual(@as(usize, 2), Launch.n);
    try t.expectEqual(@as(usize, mla_ids.chunks), Launch.seen[0].id);
    try t.expectEqual(ids.merge, Launch.seen[1].id);

    // Short prompt (5 * 512 = 2560 <= 6656) fits partials and stays on chunks_32 + merge.
    f.init();
    try t.expect(!latent.fuses(fused_prompt, dense_only, 5, 512, 512));
    try latent.sparseAttention(fused_prompt, f.stream(), 0x40, 0x50, .{}, 0xa0, 0xb0, 2051, dense_only, 0x80, 512, 32, 512, scale);
    try t.expectEqual(@as(usize, 2), Launch.n);
    try t.expectEqual(ids.chunks_32, Launch.seen[0].id);
    try t.expectEqual(ids.merge, Launch.seen[1].id);

    // Prompt chunk (5 * 4096 > 6656): BF16 paged -> chunks_32_fused, FP8 unpaged -> chunks_32_fp8_fused, FP8 paged -> chunks_32_fp8_paged_fused.
    f.init();
    try t.expect(latent.fuses(fused_prompt, dense_only, 5, 4096, 512));
    try latent.sparseAttentionFormat(fused_prompt, f.stream(), 0x40, 0x50, 0, .{ .pt = 0x60, .ps = flash_ps }, 0xa0, 0xb0, 2051, dense_only, 0x80, 4096, 32, 512, scale);
    try t.expectEqual(@as(usize, 1), Launch.n);
    try t.expectEqual(Seen{ .id = ids.chunks_32_fused, .grid = .{ 4096, 1, 1 }, .block = 256, .shared = glue.chunksSmem(32), .args = args16(&.{ 0x40, 0x50, 0xa0, 0xb0, 0x80, 4096, 32, 2051, scale_u, 5, 0x60, flash_ps }) }, Launch.seen[0]);

    f.init();
    try latent.sparseAttentionFormat(fused_prompt, f.stream(), 0x40, 0x50, 0x99, .{}, 0xa0, 0xb0, 2051, dense_only, 0x80, 4096, 32, 512, scale);
    try t.expectEqual(@as(usize, 1), Launch.n);
    try t.expectEqual(Seen{ .id = ids.chunks_32_fp8_fused, .grid = .{ 4096, 1, 1 }, .block = 256, .shared = glue.chunksSmem(32), .args = args16(&.{ 0x40, 0x50, 0x99, 0xa0, 0xb0, 0x80, 4096, 32, 2051, scale_u, 5 }) }, Launch.seen[0]);

    f.init();
    try latent.sparseAttentionFormat(fused_prompt, f.stream(), 0x40, 0x50, 0x99, .{ .pt = 0x60, .ps = flash_ps, .logical = true }, 0xa0, 0xb0, 2051, dense_only, 0x80, 4096, 32, 512, scale);
    try t.expectEqual(@as(usize, 1), Launch.n);
    try t.expectEqual(Seen{ .id = ids.chunks_32_fp8_paged_fused, .grid = .{ 4096, 1, 1 }, .block = 256, .shared = glue.chunksSmem(32), .args = args16(&.{ 0x40, 0x50, 0x99, 0xa0, 0xb0, 0x80, 4096, 32, 2051, scale_u, 5, 0x60, flash_ps }) }, Launch.seen[0]);

    // 16-head fused variants (rows < 64 with small partials capacity).
    f.init();
    try latent.sparseAttentionFormat(fused_prompt, f.stream(), 0x40, 0x50, 0, .{}, 0xa0, 0xb0, 2051, small_p, 0x80, 32, 32, 512, scale);
    try latent.sparseAttentionFormat(fused_prompt, f.stream(), 0x40, 0x50, 0x99, .{}, 0xa0, 0xb0, 2051, small_p, 0x80, 32, 32, 512, scale);
    try latent.sparseAttentionFormat(fused_prompt, f.stream(), 0x40, 0x50, 0x99, .{ .pt = 0x60, .ps = flash_ps, .logical = true }, 0xa0, 0xb0, 2051, small_p, 0x80, 32, 32, 512, scale);
    try t.expectEqual(@as(usize, 3), Launch.n);
    try t.expectEqual(ids.chunks_16_fused, Launch.seen[0].id);
    try t.expectEqual([3]u32{ 32, 2, 1 }, Launch.seen[0].grid);
    try t.expectEqual(glue.chunksSmem(16), Launch.seen[0].shared);
    try t.expectEqual(ids.chunks_16_fp8_fused, Launch.seen[1].id);
    try t.expectEqual(ids.chunks_16_fp8_paged_fused, Launch.seen[2].id);

    // TokenUnits guard rejects mismatched logical flag on paged tables.
    try t.expectError(error.TokenUnits, latent.sparseAttentionFormat(fused_prompt, f.stream(), 0x40, 0x50, 0x99, .{ .pt = 0x60, .ps = flash_ps, .logical = false }, 0xa0, 0xb0, 2051, dense_only, 0x80, 4096, 32, 512, scale));
    try t.expectError(error.TokenUnits, latent.sparseAttentionFormat(fused_prompt, f.stream(), 0x40, 0x50, 0, .{ .pt = 0x60, .ps = flash_ps, .logical = true }, 0xa0, 0xb0, 2051, dense_only, 0x80, 4096, 32, 512, scale));
}

test "GLM buffers: TF_GLM_MLA_FUSED shrinks lw=512 prefill partials to dense size, keeps full GLM-5.3 and twin inherits rows" {
    const weights = @import("cuda_weights.zig");
    const shard = @import("cuda_shard.zig");
    const AllocFake = struct {
        var next: u64 = 0x1_0000_0000;
        fn alloc(out: *u64, n: usize) callconv(.c) c_int {
            out.* = next;
            next += std.mem.alignForward(u64, n, 256);
            return 0;
        }
        fn free(_: u64) callconv(.c) c_int {
            return 0;
        }
        fn fill(_: u64, _: u8, _: usize) callconv(.c) c_int {
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = AllocFake.alloc;
    d.api.cuMemFree_v2 = AllocFake.free;
    d.api.cuMemsetD8_v2 = AllocFake.fill;

    // GLM-5.3-Flash (lw=512, rope=0) at TP=2 (HL=32), 4096-row prompt buffers.
    var layers: [1]weights.Layer = undefined;
    layers[0].mixer = .{ .mla = undefined };
    layers[0].ffn = .{ .dense = undefined };
    var w: weights.Weights = undefined;
    w.config = .{};
    w.share = try shard.Share.of(&w.config, 0, 2);
    w.layers = &layers;
    w.mtp = null;
    var unfused = try state.Buffers.initPrompt(&d, &w, state.prefill_rows, 8192, false, false);
    defer unfused.deinit();
    var fused_b = try state.Buffers.initPrompt(&d, &w, state.prefill_rows, 8192, false, true);
    defer fused_b.deinit();
    var twin = try state.Buffers.initTwin(&d, &w, &fused_b, 8192, false);
    defer twin.deinit();
    // At upstream's prefill_rows (2048): unfused is 5 sparse chunks * 2048 rows, fused 9 * 512.
    try t.expectEqual(@as(usize, 10240), unfused.dsa.partials.rows); // 5 * 2048
    try t.expectEqual(@as(usize, 4608), fused_b.dsa.partials.rows); // 9 * 512
    try t.expectEqual(@as(usize, 4608), twin.dsa.partials.rows); // twin inherits shared partials capacity
    const saved_rows: usize = 10240 - 4608;
    const saved_bytes: usize = saved_rows * (32 * 512 * 4 + 2 * 32 * 4);
    try t.expectEqual(@as(usize, 370_540_544), saved_bytes); // 369,098,752 in po + 1,441,792 in pm/pl
    try t.expectEqual(saved_bytes, unfused.arena.buf.len - fused_b.arena.buf.len);

    // Full GLM-5.3 (lw=512, rope=64 -> row=576): mla_fused=true keeps full partial_rows.
    var w_full = w;
    w_full.config = .{ .rope = 64, .kpool = 1, .i_topk = 2048, .dsa = true, .shares = 3 };
    w_full.share = try shard.Share.of(&w_full.config, 0, 3);
    var full_off = try state.Buffers.initPrompt(&d, &w_full, state.prefill_rows, 8192, false, false);
    defer full_off.deinit();
    var full_on = try state.Buffers.initPrompt(&d, &w_full, state.prefill_rows, 8192, false, true);
    defer full_on.deinit();
    try t.expectEqual(full_off.dsa.partials.rows, full_on.dsa.partials.rows);
    try t.expectEqual(full_off.arena.buf.len, full_on.arena.buf.len);
}

test "GLM latent: TF_GLM_MLA_DENSE_FUSED fuses dense prompt attention on lw=512 with zero partials and preserves decode/roped" {
    var f: Fakes = undefined;
    const scale: f32 = 0.0625;
    const scale_u: u64 = @as(u32, @bitCast(scale));
    const empty_p: latent.Partials = .{ .po = 0, .pm = 0, .pl = 0, .rows = 0 };

    // Requires mla_fused, mla_dense_fused, prompt=true, lw=512.
    const both: glue.Set = .{ .glue = &f.ks, .mla = &f.m, .prompt = true, .mla_fused = true, .mla_dense_fused = true };
    const dense_only_flag: glue.Set = .{ .glue = &f.ks, .prompt = true, .mla_fused = false, .mla_dense_fused = true };
    const decode_both: glue.Set = .{ .glue = &f.ks, .prompt = false, .mla_fused = true, .mla_dense_fused = true };
    try t.expect(latent.fusesDense(both, 512));
    try t.expect(!latent.fusesDense(dense_only_flag, 512));
    try t.expect(!latent.fusesDense(decode_both, 512));
    try t.expect(!latent.fusesDense(both, latent.roped_row));

    // Unfused path refuses zero partials (po == 0).
    f.init();
    const off_prompt: glue.Set = .{ .glue = &f.ks, .prompt = true, .mla_fused = false, .mla_dense_fused = false };
    try t.expectError(error.PartialsOverflow, latent.attentionFormat(off_prompt, f.stream(), 0x40, 0x50, 0, .{}, 0x70, empty_p, 0x80, 0x90, 64, 32, 512, 5, scale, 32));

    // BF16 paged dense fused (32 heads and 16 heads) and FP8 unpaged dense fused.
    f.init();
    try latent.attentionFormat(both, f.stream(), 0x40, 0x50, 0, .{ .pt = 0x60, .ps = flash_ps }, 0x70, empty_p, 0x80, 0x90, 2051, 32, 512, 5, scale, 32);
    try t.expectEqual(@as(usize, 1), Launch.n);
    try t.expectEqual(Seen{ .id = ids.chunks_32_dense_fused, .grid = .{ 2051, 1, 1 }, .block = 256, .shared = glue.chunksSmem(32), .args = args16(&.{ 0x40, 0x50, 0x70, 0x80, 2051, 32, scale_u, 5, 0x60, flash_ps }) }, Launch.seen[0]);

    f.init();
    try latent.attentionFormat(both, f.stream(), 0x40, 0x50, 0x99, .{}, 0x70, empty_p, 0x80, 0x90, 2051, 32, 512, 5, scale, 32);
    try t.expectEqual(@as(usize, 1), Launch.n);
    try t.expectEqual(Seen{ .id = ids.chunks_32_fp8_dense_fused, .grid = .{ 2051, 1, 1 }, .block = 256, .shared = glue.chunksSmem(32), .args = args16(&.{ 0x40, 0x50, 0x99, 0x70, 0x80, 2051, 32, scale_u, 5 }) }, Launch.seen[0]);

    f.init();
    try latent.attentionFormat(both, f.stream(), 0x40, 0x50, 0, .{}, 0x70, empty_p, 0x80, 0x90, 32, 32, 512, 1, scale, 16);
    try latent.attentionFormat(both, f.stream(), 0x40, 0x50, 0x99, .{}, 0x70, empty_p, 0x80, 0x90, 32, 32, 512, 1, scale, 16);
    try latent.attentionFormat(both, f.stream(), 0x40, 0x50, 0x99, .{ .pt = 0x60, .ps = flash_ps }, 0x70, empty_p, 0x80, 0x90, 32, 32, 512, 1, scale, 16);
    try latent.attentionFormat(both, f.stream(), 0x40, 0x50, 0x99, .{ .pt = 0x60, .ps = flash_ps }, 0x70, empty_p, 0x80, 0x90, 2051, 32, 512, 5, scale, 32);
    try t.expectEqual(@as(usize, 4), Launch.n);
    try t.expectEqual(ids.chunks_16_dense_fused, Launch.seen[0].id);
    try t.expectEqual([3]u32{ 32, 2, 1 }, Launch.seen[0].grid);
    try t.expectEqual(ids.chunks_16_fp8_dense_fused, Launch.seen[1].id);
    try t.expectEqual(Seen{ .id = ids.chunks_16_fp8_paged_dense_fused, .grid = .{ 32, 2, 1 }, .block = 256, .shared = glue.chunksSmem(16), .args = args16(&.{ 0x40, 0x50, 0x99, 0x70, 0x80, 32, 32, scale_u, 1, 0x60, flash_ps }) }, Launch.seen[2]);
    try t.expectEqual(Seen{ .id = ids.chunks_32_fp8_paged_dense_fused, .grid = .{ 2051, 1, 1 }, .block = 256, .shared = glue.chunksSmem(32), .args = args16(&.{ 0x40, 0x50, 0x99, 0x70, 0x80, 2051, 32, scale_u, 5, 0x60, flash_ps }) }, Launch.seen[3]);

    // With mla_dense_fused=true (zero partials), sparseAttentionFormat always fuses even for short prompts (rows=1, 512).
    f.init();
    try t.expect(latent.fuses(both, empty_p, 5, 1, 512));
    try t.expect(latent.fuses(both, empty_p, 5, 512, 512));
    try latent.sparseAttentionFormat(both, f.stream(), 0x40, 0x50, 0, .{ .pt = 0x60, .ps = flash_ps }, 0xa0, 0xb0, 2051, empty_p, 0x80, 512, 32, 512, scale);
    try t.expectEqual(@as(usize, 1), Launch.n);
    try t.expectEqual(ids.chunks_32_fused, Launch.seen[0].id);

    // dsa.attend at host_pos=0, rows=4096, dense_limit=2051 launches ONE dense fused call (2051 rows, nch=5) and ZERO merges.
    f.init();
    var l = layer(false);
    l.dense_limit = 2051;
    var s = scratch();
    s.partials = empty_p;
    const c: dsa.Caches = .{ .lc = 0x800_0000, .ik = 0x810_0000, .ig = 0x820_0000, .pk = 0x830_0000, .pk_rows = 4098, .pt = 0x840_0000, .ps = flash_ps };
    const k: dsa.Kernels = .{ .set = both, .ops = .{ .d = &f.d, .handle = null } };
    try dsa.attend(k, f.stream(), l, c, s, 0, 4096, 0x850_0000, 0, 8, 512);
    var buf: [8]Seen = undefined;
    const df = Launch.of(ids.chunks_32_dense_fused, &buf);
    try t.expectEqual(@as(usize, 1), df.len);
    try t.expectEqual([3]u32{ 2051, 1, 1 }, df[0].grid);
    try t.expectEqual(@as(u64, 5), df[0].args[7]); // dense_nch = chunksFor(2051) = 5, not 8
    const sf = Launch.of(ids.chunks_32_fused, &buf);
    try t.expectEqual(@as(usize, 1), sf.len);
    try t.expectEqual([3]u32{ 4096, 1, 1 }, sf[0].grid);
    try t.expectEqual(@as(usize, 0), Launch.of(ids.merge, &buf).len);

    // dsa.attend on a paged E4M3 cache with both flags: lat_write_fp8_paged, logical tf_glm_dsa_tokens (pt=0),
    // chunks_32_fp8_paged_dense_fused, and chunks_32_fp8_paged_fused, with ZERO merges.
    f.init();
    const fp8_ps: u64 = 12 * 296_960;
    const c8: dsa.Caches = .{ .lc = 0x800_0000, .ls = 0x800_0000 + 512 * 512, .ik = 0x810_0000, .ig = 0x820_0000, .pk = 0x800_0000 + 512 * 516, .pk_rows = 4098, .pt = 0x840_0000, .ps = fp8_ps };
    try dsa.attend(k, f.stream(), l, c8, s, 0, 4096, 0x850_0000, 0, 8, 512);
    const lw8 = Launch.of(ids.lat_write_fp8_paged, &buf);
    try t.expectEqual(@as(usize, 1), lw8.len);
    try t.expectEqual(@as(u64, 0x840_0000), lw8[0].args[5]);
    try t.expectEqual(fp8_ps, lw8[0].args[6]);
    const df8 = Launch.of(ids.chunks_32_fp8_paged_dense_fused, &buf);
    try t.expectEqual(@as(usize, 1), df8.len);
    try t.expectEqual([3]u32{ 2051, 1, 1 }, df8[0].grid);
    try t.expectEqual(@as(u64, 0x840_0000), df8[0].args[9]);
    try t.expectEqual(fp8_ps, df8[0].args[10]);
    const tok8 = Launch.of(ops_ids.dsa_tokens, &buf);
    try t.expectEqual(@as(usize, 1), tok8.len);
    try t.expectEqual(@as(u64, 0), tok8[0].args[5]); // logical token positions (pt=0) for paged E4M3!
    const sf8 = Launch.of(ids.chunks_32_fp8_paged_fused, &buf);
    try t.expectEqual(@as(usize, 1), sf8.len);
    try t.expectEqual([3]u32{ 4096, 1, 1 }, sf8[0].grid);
    try t.expectEqual(@as(u64, 0x840_0000), sf8[0].args[11]);
    try t.expectEqual(fp8_ps, sf8[0].args[12]);
    try t.expectEqual(@as(usize, 0), Launch.of(ids.merge, &buf).len);
}

test "GLM buffers: TF_GLM_BUF_ALIAS + TF_GLM_MLA_DENSE_FUSED phase-union layout, dead-buffer removal, non-overlap, c.dsa and twin" {
    const weights = @import("cuda_weights.zig");
    const shard = @import("cuda_shard.zig");
    const exl3 = @import("cuda_exl3.zig");
    const Range = struct { lo: u64, hi: u64 };
    const Check = struct {
        fn disjoint(ranges: []const Range, base: u64, limit: u64) !void {
            for (ranges, 0..) |a, i| {
                if (a.lo == a.hi) continue;
                try t.expect(a.lo >= base and a.hi <= limit and a.lo < a.hi);
                try t.expectEqual(@as(u64, 0), a.lo % 256);
                for (ranges[i + 1 ..]) |b| {
                    if (b.lo == b.hi) continue;
                    try t.expect(a.hi <= b.lo or b.hi <= a.lo);
                }
            }
        }
    };
    const AllocFake = struct {
        var next: u64 = 0x2_0000_0000;
        fn alloc(out: *u64, n: usize) callconv(.c) c_int {
            out.* = next;
            next += std.mem.alignForward(u64, n, 256);
            return 0;
        }
        fn free(_: u64) callconv(.c) c_int {
            return 0;
        }
        fn fill(_: u64, _: u8, _: usize) callconv(.c) c_int {
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = AllocFake.alloc;
    d.api.cuMemFree_v2 = AllocFake.free;
    d.api.cuMemsetD8_v2 = AllocFake.fill;

    // Realistic GLM-5.3-Flash EXL3+BF16 TP2 config at capacity=131072, prefill_rows=4096.
    const x3_layer: exl3.Experts = .{ .gt = 0, .ut = 0, .dt = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .k2 = 0, .uniform_gu = 8, .uniform_d = 8, .shx = true };
    var layers: [3]weights.Layer = undefined;
    layers[0].mixer = .{ .kda = .{ .proj = .{ .bf16 = 0 }, .fb = 0, .gb = 0, .o = .{ .bf16 = 0 }, .conv_w = 0, .a_log = 0, .dt_bias = 0, .norm_w = 0, .eps = 1e-5, .lower = 0, .heads = 32, .dims = 4096 } };
    layers[0].ffn = .{ .dense = .{ .w = .{ .bf16 = .{ .gu = 0, .down = 0 } }, .width = 6144, .dims = 4096, .limit = 7 } };
    layers[1].mixer = .{ .mla = layer(false) };
    layers[1].ffn = .{ .moe = .{ .router = 0, .bias = 0, .routed = undefined, .exl3 = x3_layer, .count = 288, .shared_gu = .{ .bf16 = 0 }, .shared_down = .{ .bf16 = 0 }, .shared = 1024, .top_k = 8, .scale = 1, .norm = true } };
    layers[2] = layers[1];
    var mtp_head: weights.Mtp = undefined;
    mtp_head.layer = layers[1];

    var w: weights.Weights = undefined;
    w.config = .{ .exl3 = true };
    w.share = try shard.Share.of(&w.config, 0, 2);
    w.layers = &layers;
    w.mtp = mtp_head;

    const cap: usize = 131_072;
    var b_base = try state.Buffers.initPromptOptions(&d, &w, state.prefill_rows, cap, .{});
    defer b_base.deinit();
    var b_e3 = try state.Buffers.initPromptOptions(&d, &w, state.prefill_rows, cap, .{ .mla_fused = true });
    defer b_e3.deinit();
    var b_df = try state.Buffers.initPromptOptions(&d, &w, state.prefill_rows, cap, .{ .mla_fused = true, .mla_dense_fused = true });
    defer b_df.deinit();
    var b_alias_e3 = try state.Buffers.initPromptOptions(&d, &w, state.prefill_rows, cap, .{ .mla_fused = true, .buf_alias = true });
    defer b_alias_e3.deinit();
    var b_rank1 = try state.Buffers.initPromptOptions(&d, &w, state.prefill_rows, cap, .{ .mla_fused = true, .mla_dense_fused = true, .buf_alias = true });
    defer b_rank1.deinit();

    // Dense fused omits all 6656 partial rows from E3.
    try t.expectEqual(@as(usize, 0), b_df.dsa.partials.rows);
    try t.expectEqual(@as(u64, 0), b_df.dsa.partials.po);
    try t.expectEqual(@as(u64, 0), b_df.dsa.partials.pm);
    try t.expectEqual(@as(u64, 0), b_df.dsa.partials.pl);
    const e3_partials_bytes: usize = 4608 * (32 * 512 * 4 + 2 * 32 * 4); // 9 * 512 rows at prefill_rows 2048
    try t.expectEqual(e3_partials_bytes, b_e3.arena.buf.len - b_df.arena.buf.len);

    // Rank 1: dead EXL3/BF16 buffers omitted, mx aliased to x, separate DSA/MoE router_part, massive VRAM savings.
    try t.expectEqual(@as(usize, 0), b_rank1.dsa.partials.rows);
    try t.expectEqual(@as(u64, 0), b_rank1.dsa.partials.po);
    try t.expectEqual(@as(u64, 0), b_rank1.moe.eact);
    try t.expectEqual(@as(u64, 0), b_rank1.dense.tmp);
    try t.expectEqual(b_rank1.x, b_rank1.mx);
    try t.expect(b_rank1.moe.router_part != 0 and b_rank1.dsa.router_part != 0 and b_rank1.moe.router_part != b_rank1.dsa.router_part);
    try t.expect(b_rank1.arena.buf.len < b_alias_e3.arena.buf.len);
    // Measured on the real TP2 pair at 4096-row prompts: e.bp 3143.6 -> 1246.0 MiB, 1897.6 MiB saved. The bar
    // scales with prefill_rows (the phase buffers do too), so it stays honest at upstream's 2048.
    const bar: usize = (1800 * 1024 * 1024) / 4096 * state.prefill_rows;
    try t.expect(b_e3.arena.buf.len - b_rank1.arena.buf.len > bar);

    // Verify every common buffer is disjoint from every other common buffer AND every phase buffer.
    const base_ptr = b_rank1.arena.buf.ptr;
    const end_ptr = base_ptr + b_rank1.arena.buf.len;
    const R: usize = state.prefill_rows;
    const common = [_]Range{
        .{ .lo = b_rank1.ids, .hi = b_rank1.ids + R * 4 },
        .{ .lo = b_rank1.x, .hi = b_rank1.x + R * 4 * 4096 * 2 },
        .{ .lo = b_rank1.normed, .hi = b_rank1.normed + R * 4096 * 2 },
        .{ .lo = b_rank1.xs, .hi = b_rank1.xs + R * (4096 / 64) * 4 },
        .{ .lo = b_rank1.post, .hi = b_rank1.post + R * 4 * 4 },
        .{ .lo = b_rank1.comb, .hi = b_rank1.comb + R * 16 * 4 },
        .{ .lo = b_rank1.hcpart, .hi = b_rank1.hcpart + glue.hcPartBytes(R) },
        .{ .lo = b_rank1.gathered, .hi = b_rank1.gathered + 2 * R * 4096 * 4 },
        .{ .lo = b_rank1.dsa.dummy, .hi = b_rank1.dsa.dummy + 4 },
        .{ .lo = b_rank1.kda.mm_part, .hi = b_rank1.kda.mm_part + 4 },
        .{ .lo = b_rank1.hidden, .hi = b_rank1.hidden + R * 4096 * 2 },
        .{ .lo = b_rank1.fnormed, .hi = b_rank1.fnormed + R * 4096 * 2 },
        .{ .lo = b_rank1.fxs, .hi = b_rank1.fxs + R * (4096 / 64) * 4 },
        .{ .lo = b_rank1.logits, .hi = b_rank1.logits + state.prompt_heads * w.share.vocab.len() * 2 },
        .{ .lo = b_rank1.part, .hi = b_rank1.part + R * 4096 * 4 },
    };
    const kda_r = [_]Range{
        .{ .lo = b_rank1.kproj, .hi = b_rank1.kproj + R * @import("cuda_kda_block.zig").rowWidth(32) * 2 },
        .{ .lo = b_rank1.kda.ka, .hi = b_rank1.kda.ka + R * 4096 * 2 },
        .{ .lo = b_rank1.kda.kg, .hi = b_rank1.kda.kg + R * 4096 * 2 },
        .{ .lo = b_rank1.kda.saves.out, .hi = b_rank1.kda.saves.out + R * 4096 * 2 },
        .{ .lo = b_rank1.kda.saves.k, .hi = b_rank1.kda.saves.k + R * 4096 * 4 },
        .{ .lo = b_rank1.kda.saves.v, .hi = b_rank1.kda.saves.v + R * 4096 * 2 },
        .{ .lo = b_rank1.kda.saves.g, .hi = b_rank1.kda.saves.g + R * 4096 * 4 },
        .{ .lo = b_rank1.kda.saves.b, .hi = b_rank1.kda.saves.b + R * 32 * 4 },
        .{ .lo = b_rank1.kda.wide.q, .hi = b_rank1.kda.wide.q + R * 4096 * 4 },
        .{ .lo = b_rank1.kda.wide.y, .hi = b_rank1.kda.wide.y + R * 4096 * 2 },
    };
    const dsa_r = [_]Range{
        .{ .lo = b_rank1.dsa.dp, .hi = b_rank1.dsa.dp + R * (1536 + 512) * 2 },
        .{ .lo = b_rank1.dsa.qr, .hi = b_rank1.dsa.qr + R * 1536 * 2 },
        .{ .lo = b_rank1.dsa.lat, .hi = b_rank1.dsa.lat + R * 512 * 2 },
        .{ .lo = b_rank1.dsa.q, .hi = b_rank1.dsa.q + R * 32 * 256 * 2 },
        .{ .lo = b_rank1.dsa.router_part, .hi = b_rank1.dsa.router_part + glue.router_ks * R * 128 * 4 },
        .{ .lo = b_rank1.dsa.qa, .hi = b_rank1.dsa.qa + R * 32 * 512 * 2 },
        .{ .lo = b_rank1.dsa.ol, .hi = b_rank1.dsa.ol + R * 32 * 512 * 2 },
        .{ .lo = b_rank1.dsa.vn, .hi = b_rank1.dsa.vn + R * 32 * 256 * 2 },
        .{ .lo = b_rank1.dsa.qi, .hi = b_rank1.dsa.qi + R * 32 * 128 * 2 },
        .{ .lo = b_rank1.dsa.select.scores, .hi = b_rank1.dsa.select.scores + 512 * (cap / 4) * 4 },
        .{ .lo = b_rank1.dsa.tokens, .hi = b_rank1.dsa.tokens + R * 2051 * 4 },
        .{ .lo = b_rank1.dsa.counts, .hi = b_rank1.dsa.counts + R * 4 },
    };
    const dense_r = [_]Range{
        .{ .lo = b_rank1.dense.gu, .hi = b_rank1.dense.gu + R * 2 * 6144 * 2 },
        .{ .lo = b_rank1.dense.act, .hi = b_rank1.dense.act + R * 6144 * 2 },
        .{ .lo = b_rank1.dense.xs_act, .hi = b_rank1.dense.xs_act + R * (6144 / 64) * 4 },
    };
    const moe_r = [_]Range{
        .{ .lo = b_rank1.moe.mlog, .hi = b_rank1.moe.mlog + R * 288 * 4 },
        .{ .lo = b_rank1.moe.router_part, .hi = b_rank1.moe.router_part + glue.router_ks * R * 288 * 4 },
        .{ .lo = b_rank1.moe.pick, .hi = b_rank1.moe.pick + R * 9 * 4 },
        .{ .lo = b_rank1.moe.wts, .hi = b_rank1.moe.wts + R * 9 * 4 },
        .{ .lo = b_rank1.moe.ey, .hi = b_rank1.moe.ey + R * 9 * 4096 * 4 },
        .{ .lo = b_rank1.moe.sgu, .hi = b_rank1.moe.sgu + R * 2 * 1024 * 2 },
        .{ .lo = b_rank1.moe.sact, .hi = b_rank1.moe.sact + R * 1024 * 2 },
        .{ .lo = b_rank1.moe.sy, .hi = b_rank1.moe.sy + R * 4096 * 4 },
        .{ .lo = b_rank1.moe.x3.picks, .hi = b_rank1.moe.x3.picks + exl3.scratchFor(R, 4096, 1024, true, x3_layer)[0] },
    };
    const mtp_r = [_]Range{
        .{ .lo = b_rank1.hin, .hi = b_rank1.hin + R * 4096 * 2 },
        .{ .lo = b_rank1.me, .hi = b_rank1.me + R * 4096 * 2 },
        .{ .lo = b_rank1.mcat, .hi = b_rank1.mcat + R * 2 * 4096 * 2 },
    };
    try Check.disjoint(&(common ++ kda_r), base_ptr, end_ptr);
    try Check.disjoint(&(common ++ dsa_r), base_ptr, end_ptr);
    try Check.disjoint(&(common ++ dense_r), base_ptr, end_ptr);
    try Check.disjoint(&(common ++ moe_r), base_ptr, end_ptr);
    try Check.disjoint(&(common ++ mtp_r), base_ptr, end_ptr);
    // All phases share the same phase base!
    try t.expectEqual(b_rank1.kproj, b_rank1.dsa.dp);
    try t.expectEqual(b_rank1.kproj, b_rank1.dense.gu);
    try t.expectEqual(b_rank1.kproj, b_rank1.moe.mlog);
    try t.expectEqual(b_rank1.kproj, b_rank1.hin);

    // Pair twin of aliased prompt buffers inherits zero partials, owns its own common fields, and aliases twin.mx = twin.x.
    var twin = try state.Buffers.initTwin(&d, &w, &b_rank1, cap, false);
    defer twin.deinit();
    try t.expectEqual(@as(usize, 0), twin.dsa.partials.rows);
    try t.expectEqual(@as(u64, 0), twin.dsa.partials.po);
    try t.expectEqual(twin.x, twin.mx);
    try t.expect(twin.x != b_rank1.x and twin.normed != b_rank1.normed and twin.gathered != b_rank1.gathered and twin.part != b_rank1.part);
    try t.expectEqual(b_rank1.moe.ey, twin.moe.ey);
    try t.expectEqual(b_rank1.dsa.qa, twin.dsa.qa);

    // Without MTP head (w.mtp == null): MTP buffers are zeroed.
    var w_nomtp = w;
    w_nomtp.mtp = null;
    var b_nomtp = try state.Buffers.initPromptOptions(&d, &w_nomtp, state.prefill_rows, cap, .{ .mla_fused = true, .mla_dense_fused = true, .buf_alias = true });
    defer b_nomtp.deinit();
    try t.expectEqual(@as(u64, 0), b_nomtp.hin);
    try t.expectEqual(@as(u64, 0), b_nomtp.me);
    try t.expectEqual(@as(u64, 0), b_nomtp.mcat);
    try t.expectEqual(@as(u64, 0), b_nomtp.mx);

    // NVFP4 layers keep dense.tmp and moe.eact allocated and non-overlapping.
    var nv_layers = layers;
    nv_layers[0].ffn = .{ .dense = .{ .w = .{ .nvfp4 = undefined }, .width = 6144, .dims = 4096, .limit = 7 } };
    nv_layers[1].ffn.moe.exl3 = null;
    nv_layers[2].ffn.moe.exl3 = null;
    var w_nv = w;
    w_nv.config.exl3 = false;
    w_nv.layers = &nv_layers;
    w_nv.mtp = null;
    var b_nv = try state.Buffers.initPromptOptions(&d, &w_nv, state.prefill_rows, cap, .{ .mla_fused = true, .mla_dense_fused = true, .buf_alias = true });
    defer b_nv.deinit();
    try t.expect(b_nv.dense.tmp != 0 and b_nv.moe.eact != 0);
    try t.expect(b_nv.dense.tmp + R * 6144 * 2 <= b_nv.dense.gu);
    try t.expect(b_nv.moe.eact + R * 9 * 1024 * 2 <= b_nv.moe.ey);

    // Full GLM-5.3 (c.dsa=true, rope=64): dsa.tokens & dsa.counts stay in COMMON (disjoint from MoE/Dense), partials kept.
    var w_full = w;
    w_full.config = .{ .rope = 64, .kpool = 1, .i_topk = 2048, .dsa = true, .shares = 3, .exl3 = true };
    w_full.share = try shard.Share.of(&w_full.config, 0, 3);
    w_full.mtp = null;
    var b_full = try state.Buffers.initPromptOptions(&d, &w_full, state.prefill_rows, 8192, .{ .mla_fused = true, .mla_dense_fused = true, .buf_alias = true });
    defer b_full.deinit();
    try t.expect(b_full.dsa.partials.rows > 0 and b_full.dsa.partials.po != 0);
    try t.expect(b_full.dsa.tokens + R * 2048 * 4 <= b_full.moe.mlog);
    try t.expect(b_full.dsa.counts + R * 4 <= b_full.moe.mlog);
}

test "GLM buffers: TF_GLM_EXL3_PROMPT_TAIL shrinks ey and x3, stays disjoint under TF_GLM_BUF_ALIAS, and preserves twin/NVFP4" {
    const weights = @import("cuda_weights.zig");
    const shard = @import("cuda_shard.zig");
    const exl3 = @import("cuda_exl3.zig");
    const Range = struct { lo: u64, hi: u64 };
    const Check = struct {
        fn disjoint(ranges: []const Range, base: u64, limit: u64) !void {
            for (ranges, 0..) |a, i| {
                if (a.lo == a.hi) continue;
                try t.expect(a.lo >= base and a.hi <= limit and a.lo < a.hi);
                try t.expectEqual(@as(u64, 0), a.lo % 256);
                for (ranges[i + 1 ..]) |b| {
                    if (b.lo == b.hi) continue;
                    try t.expect(a.hi <= b.lo or b.hi <= a.lo);
                }
            }
        }
    };
    const AllocFake = struct {
        var next: u64 = 0x4_0000_0000;
        fn alloc(out: *u64, n: usize) callconv(.c) c_int {
            out.* = next;
            next += std.mem.alignForward(u64, n, 256);
            return 0;
        }
        fn free(_: u64) callconv(.c) c_int {
            return 0;
        }
        fn fill(_: u64, _: u8, _: usize) callconv(.c) c_int {
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = AllocFake.alloc;
    d.api.cuMemFree_v2 = AllocFake.free;
    d.api.cuMemsetD8_v2 = AllocFake.fill;

    const x3_layer: exl3.Experts = .{ .gt = 0, .ut = 0, .dt = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .k2 = 0, .uniform_gu = 8, .uniform_d = 8, .shx = true };
    var layers: [3]weights.Layer = undefined;
    layers[0].mixer = .{ .kda = .{ .proj = .{ .bf16 = 0 }, .fb = 0, .gb = 0, .o = .{ .bf16 = 0 }, .conv_w = 0, .a_log = 0, .dt_bias = 0, .norm_w = 0, .eps = 1e-5, .lower = 0, .heads = 32, .dims = 4096 } };
    layers[0].ffn = .{ .dense = .{ .w = .{ .bf16 = .{ .gu = 0, .down = 0 } }, .width = 6144, .dims = 4096, .limit = 7 } };
    layers[1].mixer = .{ .mla = layer(false) };
    layers[1].ffn = .{ .moe = .{ .router = 0, .bias = 0, .routed = undefined, .exl3 = x3_layer, .count = 288, .shared_gu = .{ .bf16 = 0 }, .shared_down = .{ .bf16 = 0 }, .shared = 1024, .top_k = 8, .scale = 1, .norm = true } };
    layers[2] = layers[1];
    var mtp_head: weights.Mtp = undefined;
    mtp_head.layer = layers[1];

    var w: weights.Weights = undefined;
    w.config = .{ .exl3 = true };
    w.share = try shard.Share.of(&w.config, 0, 2);
    w.layers = &layers;
    w.mtp = mtp_head;

    const R: usize = state.prefill_rows;
    const cap: usize = 131_072;
    var b_base = try state.Buffers.initPromptOptions(&d, &w, R, cap, .{});
    defer b_base.deinit();
    var b_tail = try state.Buffers.initPromptOptions(&d, &w, R, cap, .{ .exl3_prompt_tail = true });
    defer b_tail.deinit();
    try t.expect(!b_base.exl3_prompt_tail);
    try t.expect(b_tail.exl3_prompt_tail);
    // Both terms scale with the prompt pass's rows (the ey slot row-set and the x3 picks/buffer difference);
    // the second was measured at 4096 rows, so divide it back before scaling to this build's prefill_rows.
    const tail_saved = (R * 4096 * 4) +
        (104 * 1024 * 1024 - (96 * 1024 * 1024 + 128 * 1024)) / 4096 * state.prefill_rows;
    try t.expectEqual(tail_saved, b_base.arena.buf.len - b_tail.arena.buf.len);

    var b_rank1 = try state.Buffers.initPromptOptions(&d, &w, R, cap, .{ .mla_fused = true, .mla_dense_fused = true, .buf_alias = true });
    defer b_rank1.deinit();
    var b_rank12 = try state.Buffers.initPromptOptions(&d, &w, R, cap, .{ .mla_fused = true, .mla_dense_fused = true, .buf_alias = true, .exl3_prompt_tail = true });
    defer b_rank12.deinit();
    try t.expect(b_rank12.exl3_prompt_tail);
    try t.expectEqual(@as(u64, 0), b_rank12.moe.eact);
    try t.expectEqual(tail_saved, b_rank1.arena.buf.len - b_rank12.arena.buf.len);
    const pb = exl3.promptPicksBytes(R);
    const x3_tail_len = exl3.scratchForMode(R, 4096, 1024, true, x3_layer, true)[0];
    const moe_r2 = [_]Range{
        .{ .lo = b_rank12.moe.mlog, .hi = b_rank12.moe.mlog + R * 288 * 4 },
        .{ .lo = b_rank12.moe.router_part, .hi = b_rank12.moe.router_part + glue.router_ks * R * 288 * 4 },
        .{ .lo = b_rank12.moe.pick, .hi = b_rank12.moe.pick + R * 9 * 4 },
        .{ .lo = b_rank12.moe.wts, .hi = b_rank12.moe.wts + R * 9 * 4 },
        .{ .lo = b_rank12.moe.ey, .hi = b_rank12.moe.ey + R * 8 * 4096 * 4 },
        .{ .lo = b_rank12.moe.sgu, .hi = b_rank12.moe.sgu + R * 2 * 1024 * 2 },
        .{ .lo = b_rank12.moe.sact, .hi = b_rank12.moe.sact + R * 1024 * 2 },
        .{ .lo = b_rank12.moe.sy, .hi = b_rank12.moe.sy + R * 4096 * 4 },
        .{ .lo = b_rank12.moe.x3.picks, .hi = b_rank12.moe.x3.picks + pb },
        .{ .lo = b_rank12.moe.x3.picks + pb, .hi = b_rank12.moe.x3.picks + x3_tail_len },
    };
    const r12_base = b_rank12.arena.buf.ptr;
    const r12_end = r12_base + b_rank12.arena.buf.len;
    try Check.disjoint(&moe_r2, r12_base, r12_end);

    // Twin inherits exl3_prompt_tail, 8-slot ey, and tail x3.
    var twin12 = try state.Buffers.initTwin(&d, &w, &b_rank12, cap, false);
    defer twin12.deinit();
    try t.expect(twin12.exl3_prompt_tail);
    try t.expectEqual(b_rank12.moe.ey, twin12.moe.ey);
    try t.expectEqual(b_rank12.moe.x3.picks, twin12.moe.x3.picks);

    // Joint twin also sizes its own ey to 8 slots when exl3_prompt_tail is active.
    var twin12_j = try state.Buffers.initTwin(&d, &w, &b_rank12, cap, true);
    defer twin12_j.deinit();
    var twin1_j = try state.Buffers.initTwin(&d, &w, &b_rank1, cap, true);
    defer twin1_j.deinit();
    try t.expectEqual(@as(usize, R * 4096 * 4), twin1_j.arena.buf.len - twin12_j.arena.buf.len);

    // Non-EXL3 (NVFP4) keeps 9-slot ey even if exl3_prompt_tail=true.
    var nv_layers = layers;
    nv_layers[1].ffn.moe.exl3 = null;
    nv_layers[2].ffn.moe.exl3 = null;
    var w_nv = w;
    w_nv.config.exl3 = false;
    w_nv.layers = &nv_layers;
    w_nv.mtp = null;
    var b_nv = try state.Buffers.initPromptOptions(&d, &w_nv, R, cap, .{ .mla_fused = true, .mla_dense_fused = true, .buf_alias = true });
    defer b_nv.deinit();
    var b_nv_tail = try state.Buffers.initPromptOptions(&d, &w_nv, R, cap, .{ .mla_fused = true, .mla_dense_fused = true, .buf_alias = true, .exl3_prompt_tail = true });
    defer b_nv_tail.deinit();
    try t.expect(!b_nv_tail.exl3_prompt_tail);
    try t.expectEqual(b_nv.arena.buf.len, b_nv_tail.arena.buf.len);
}
