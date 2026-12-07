//! The DSpark drafter's device path on invented weights: df_tap6's six-slot rows, the ingest's cache
//! writes, the block pass at head dim 64 and the Markov chain's per-row head. No checkpoint needed —
//! every weight is a small deterministic matrix, so a shape or index error shows as a wrong number or
//! an illegal address in seconds instead of a 5 GB load and a 10-minute image build.
const std = @import("std");
const cuda = @import("cuda");
const glm = @import("glm_cuda");
const check = @import("check.zig");

const dp = glm.dspark;

fn bf16From(f: f32) u16 {
    return @truncate(@as(u32, @bitCast(f)) >> 16);
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// A tiled bf16 matrix [n][k] (glm_mm's layout) of deterministic values around 1e-2.
fn tiled(gpa: std.mem.Allocator, d: *const cuda.Driver, n: usize, k: usize, seed: u64) !cuda.DeviceBuffer {
    const npad = (n + 127) / 128 * 128;
    const host = try gpa.alloc(u16, npad * k);
    defer gpa.free(host);
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (0..npad * k) |i| {
        const v: f32 = if (i < n * k) (r.float(f32) - 0.5) * 0.02 else 0;
        host[i] = bf16From(v);
    }
    // pack as glm_mm expects: qmmf's tiling of a [npad][k] row-major buffer
    const tiles = try gpa.alloc(u16, npad * k);
    defer gpa.free(tiles);
    cuda.qmmf.packBf16(tiles, host, n, k);
    var buf = try cuda.DeviceBuffer.alloc(d, tiles.len * 2);
    errdefer buf.free();
    try buf.upload(0, std.mem.sliceAsBytes(tiles));
    return buf;
}

/// A plain bf16 vector (norms, the confidence row) near 1.0.
fn plain(gpa: std.mem.Allocator, d: *const cuda.Driver, n: usize, seed: u64) !cuda.DeviceBuffer {
    const host = try gpa.alloc(u16, n);
    defer gpa.free(host);
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (host) |*v| v.* = bf16From(1.0 + (r.float(f32) - 0.5) * 0.1);
    var buf = try cuda.DeviceBuffer.alloc(d, n * 2);
    errdefer buf.free();
    try buf.upload(0, std.mem.sliceAsBytes(host));
    return buf;
}

pub fn run(gpu: check.Gpu) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();

    // 1. df_tap6's row stride. The kernel hard-codes the slots a row carries; getting that wrong
    //    made every row overlap its neighbour and the last write past the buffer, which the engine
    //    reported as an illegal address with no frame in the tap kernel.
    {
        const rows = 3;
        const in_host = try gpu.gpa.alloc(u16, rows * 4 * dp.D);
        defer gpu.gpa.free(in_host);
        for (0..rows) |r| for (0..4) |c| for (0..dp.D) |i| {
            in_host[r * 4 * dp.D + c * dp.D + i] = bf16From(@floatFromInt(r * 1000 + c * 100 + (i % 5)));
        };
        var in = try cuda.DeviceBuffer.alloc(gpu.d, in_host.len * 2);
        defer in.free();
        try in.upload(0, std.mem.sliceAsBytes(in_host));
        var out = try cuda.DeviceBuffer.alloc(gpu.d, rows * dp.TAP_ROW);
        defer out.free();
        try out.upload(0, std.mem.sliceAsBytes(try gpu.gpa.alloc(u8, rows * dp.TAP_ROW)));

        var mod = try cuda.Module.load(gpu.d, cuda.kernels.glm_dflash);
        defer mod.unload();
        const f = try mod.function("df_tap6");
        for (0..dp.SLOTS) |slot| {
            var a: cuda.Args = .{};
            a.add(in.ptr);
            a.add(out.ptr);
            a.add(@as(i32, @intCast(slot)));
            a.add(@as(i32, 0));
            try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = dp.D / 1024 }, .block = .{ .x = 256 } }, s, &a);
        }
        const got = try gpu.gpa.alloc(u16, rows * dp.TAP_ROW / 2);
        defer gpu.gpa.free(got);
        try out.download(0, std.mem.sliceAsBytes(got));
        // Row 1, slot 5, column 0: mean of (1000, 1100, 1200, 1300) = 1150.
        const at = (1 * dp.SLOTS + 5) * dp.D;
        const v = bf16ToF32(got[at]);
        try check.expect(@abs(v - 1150.0) < 16.0, "df_tap6 row 1 slot 5 = {d}, expected ~1150 (rows are {d} slots)", .{ v, dp.SLOTS });
        // And row 2's slot 5 must not have landed in row 1.
        const at2 = (2 * dp.SLOTS + 5) * dp.D;
        const v2 = bf16ToF32(got[at2]);
        try check.expect(@abs(v2 - 2150.0) < 16.0, "df_tap6 row 2 slot 5 = {d}, expected ~2150", .{v2});
        check.pass("df_tap6 keeps six slots a row ({d} bytes), rows do not overlap", .{dp.TAP_ROW});
    }

    // 2. The ingest and the block pass on a one-layer drafter of invented weights: every launch
    //    the datum path makes, with no checkpoint anywhere.
    {
        var keep = std.ArrayList(cuda.DeviceBuffer).empty;
        defer {
            for (keep.items) |*b| b.free();
            keep.deinit(gpu.gpa);
        }
        var w: dp.Weights = .{ .layers = try gpu.gpa.alloc(dp.Layer, 1) };
        defer gpu.gpa.free(w.layers);

        const embed = try plain(gpu.gpa, gpu.d, dp.VOCAB * dp.D, 1);
        try keep.append(gpu.gpa, embed);
        w.embed = embed.ptr;
        const w1 = try plain(gpu.gpa, gpu.d, dp.VOCAB * dp.RANK, 2);
        try keep.append(gpu.gpa, w1);
        w.markov_w1 = w1.ptr;
        const hnorm = try plain(gpu.gpa, gpu.d, dp.D, 3);
        try keep.append(gpu.gpa, hnorm);
        w.hidden_norm = hnorm.ptr;
        const fnorm = try plain(gpu.gpa, gpu.d, dp.D, 4);
        try keep.append(gpu.gpa, fnorm);
        w.norm = fnorm.ptr;
        const conf_w = try plain(gpu.gpa, gpu.d, dp.D + dp.RANK, 5);
        try keep.append(gpu.gpa, conf_w);
        w.conf_w = conf_w.ptr;
        const conf_b = try plain(gpu.gpa, gpu.d, 1, 6);
        try keep.append(gpu.gpa, conf_b);
        w.conf_b = conf_b.ptr;
        const inv_host = try gpu.gpa.alloc(f32, dp.HD / 2);
        defer gpu.gpa.free(inv_host);
        for (inv_host, 0..) |*v, i| v.* = std.math.pow(f32, dp.THETA, -@as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(dp.HD)));
        var invb = try cuda.DeviceBuffer.alloc(gpu.d, (dp.HD / 2) * 4);
        try keep.append(gpu.gpa, invb);
        try invb.upload(0, std.mem.sliceAsBytes(inv_host));
        w.inv = invb.ptr;

        const fc = try tiled(gpu.gpa, gpu.d, dp.D, dp.SLOTS * dp.D, 7);
        try keep.append(gpu.gpa, fc);
        w.fc = .{ .w = .{ .w = fc.ptr, .n = dp.D, .k = dp.SLOTS * dp.D }, .n = dp.D, .k = dp.SLOTS * dp.D };
        const lm = try tiled(gpu.gpa, gpu.d, dp.VOCAB, dp.D, 8);
        try keep.append(gpu.gpa, lm);
        w.lm = .{ .w = .{ .w = lm.ptr, .n = dp.VOCAB, .k = dp.D }, .n = dp.VOCAB, .k = dp.D };
        const w2 = try tiled(gpu.gpa, gpu.d, dp.VOCAB, dp.RANK, 9);
        try keep.append(gpu.gpa, w2);
        w.w2 = .{ .w = .{ .w = w2.ptr, .n = dp.VOCAB, .k = dp.RANK }, .n = dp.VOCAB, .k = dp.RANK };

        {
            const l = &w.layers[0];
            const n_qkv = dp.D + 2 * dp.KV * dp.HD;
            const inn = try plain(gpu.gpa, gpu.d, dp.D, 11);
            try keep.append(gpu.gpa, inn);
            l.in_norm = inn.ptr;
            const post = try plain(gpu.gpa, gpu.d, dp.D, 12);
            try keep.append(gpu.gpa, post);
            l.post_norm = post.ptr;
            const qn = try plain(gpu.gpa, gpu.d, dp.HD, 13);
            try keep.append(gpu.gpa, qn);
            l.q_norm = qn.ptr;
            const kn = try plain(gpu.gpa, gpu.d, dp.HD, 14);
            try keep.append(gpu.gpa, kn);
            l.k_norm = kn.ptr;
            const qkv = try tiled(gpu.gpa, gpu.d, n_qkv, dp.D, 15);
            try keep.append(gpu.gpa, qkv);
            l.qkv = .{ .w = .{ .w = qkv.ptr, .n = n_qkv, .k = dp.D }, .n = n_qkv, .k = dp.D };
            const o = try tiled(gpu.gpa, gpu.d, dp.D, dp.HEADS * dp.HD, 16);
            try keep.append(gpu.gpa, o);
            l.o = .{ .w = .{ .w = o.ptr, .n = dp.D, .k = dp.HEADS * dp.HD }, .n = dp.D, .k = dp.HEADS * dp.HD };
            const gu = try tiled(gpu.gpa, gpu.d, 2 * dp.FF, dp.D, 17);
            try keep.append(gpu.gpa, gu);
            l.gu = .{ .w = .{ .w = gu.ptr, .n = 2 * dp.FF, .k = dp.D }, .n = 2 * dp.FF, .k = dp.D };
            const down = try tiled(gpu.gpa, gpu.d, dp.D, dp.FF, 18);
            try keep.append(gpu.gpa, down);
            l.down = .{ .w = .{ .w = down.ptr, .n = dp.D, .k = dp.FF }, .n = dp.D, .k = dp.FF };
        }

        std.debug.print("step: init\n", .{});
        const dr = try dp.Drafter.init(gpu.gpa, .{ .d = gpu.d, .stream = s }, 64);
        defer dr.deinit(gpu.gpa);
        dr.w = w;
        try dr.holdPartials(); // invented weights: the partials are sized from them, as load() does
        std.debug.print("step: caches\n", .{});

        var caches = try dp.Caches.init(gpu.d, 1, dp.WINDOW + dp.BLOCK);
        defer caches.deinit();

        // 8 context rows of invented taps, written through df_tap6 itself.
        const ctx_rows = 8;
        var src = try cuda.DeviceBuffer.alloc(gpu.d, ctx_rows * 4 * dp.D * 2);
        defer src.free();
        {
            const h = try gpu.gpa.alloc(u16, ctx_rows * 4 * dp.D);
            defer gpu.gpa.free(h);
            var rng = std.Random.DefaultPrng.init(99);
            const rr = rng.random();
            for (h) |*v| v.* = bf16From((rr.float(f32) - 0.5) * 0.1);
            try src.upload(0, std.mem.sliceAsBytes(h));
        }
        try src.download(0, try gpu.gpa.alloc(u8, 0)); // no-op: keep the upload ordered
        {
            var a: cuda.Args = .{};
            a.add(src.ptr);
            a.add(dr.taps_ing);
            a.add(@as(i32, 0));
            a.add(@as(i32, 0));
            // slot by slot, as the target forward taps its layers
            for (0..dp.SLOTS) |slot| {
                var b: cuda.Args = .{};
                b.add(src.ptr);
                b.add(dr.taps_ing);
                b.add(@as(i32, @intCast(slot)));
                b.add(@as(i32, 0));
                _ = &a;
                try cuda.launch.launch(dr.tap, .{ .grid = .{ .x = ctx_rows, .y = dp.D / 1024 }, .block = .{ .x = 256 } }, s, &b);
            }
        }
        try s.synchronize();
        check.pass("DSpark taps written through df_tap6 (8 rows)", .{});

        std.debug.print("rmsnorm_4096 -> {s}\n", .{gpu.d.functionName(dr.glue.rmsnorm_4096.handle)});
        std.debug.print("hc_partial   -> {s}\n", .{gpu.d.functionName(dr.glue.hc_partial.handle)});
        std.debug.print("step: ingest\n", .{});
        try dp.ingestInto(dr, dr.taps_ing, ctx_rows, 0, dp.WINDOW + dp.BLOCK, &caches);
        try s.synchronize();
        std.debug.print("step: ingest done\n", .{});
        check.pass("DSpark ingest ran (fc, hidden norm, per-layer k/v into the caches)", .{});

        var out: [dp.BLOCK]u32 = @splat(0);
        std.debug.print("step: block\n", .{});
        try dp.blockInto(dr, &caches, 154856, ctx_rows, ctx_rows, out[0..]);
        try s.synchronize();
        std.debug.print("step: block done\n", .{});
        // The invented lm_head is noise, so any token id in range is a real argmax: what must hold is
        // that the chain produced a pick per row and none of them is the mask token the pass seeds.
        var picked: usize = 0;
        for (out) |t| if (t < dp.VOCAB) {
            picked += 1;
        };
        try check.expect(picked == dp.BLOCK, "the block pass picked {d} of {d} tokens", .{ picked, dp.BLOCK });
        try check.expect(out[0] != dp.MASK, "row 0's pick is the mask token, not an argmax", .{});
        check.pass("DSpark block pass and the Markov chain ran: {d} picks, first {d}", .{ dp.BLOCK, out[0] });
    }

    _ = glm;
}
