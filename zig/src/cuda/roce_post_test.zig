//! The actual RoCE gather/post launch, its frozen gather prefix and refusals, recorded without a GPU.
const std = @import("std");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const Gather = @import("roce.zig").Gather;
const Layout = @import("roce_layout.zig").Layout;
const post = @import("roce_launch.zig");
const t = std.testing;
const Seen = struct {
    var calls: usize = 0;
    var f: usize = 0;
    var grid: u32 = 0;
    var block: u32 = 0;
    var args: [20]u64 = @splat(0);
    fn launch(fun: abi.Function, gx: c_uint, _: c_uint, _: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, argv: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        calls += 1;
        f = @intFromPtr(fun);
        grid = gx;
        block = bx;
        args = @splat(0);
        const argc: usize = switch (f) {
            2 => 20,
            5 => 15, // roce_gather_strided
            else => 14,
        };
        for (0..argc) |i| {
            const p = argv.?[i].?;
            args[i] = if (i == 2 or i == 3 or (i >= 10 and i <= 13) or i >= 18)
                @as(*align(1) const u32, @ptrCast(p)).*
            else
                @as(*align(1) const u64, @ptrCast(p)).*;
        }
        return abi.success;
    }
};
fn gather(d: *Driver) Gather {
    var g: Gather = undefined;
    g.d = d;
    g.f = .{ .d = d, .handle = @ptrFromInt(1) };
    g.post_fn = .{ .d = d, .handle = @ptrFromInt(2) };
    g.sum_f32_fn = .{ .d = d, .handle = @ptrFromInt(3) };
    g.strided_fn = .{ .d = d, .handle = @ptrFromInt(5) };
    g.region_dev = 0x100000;
    g.layout = Layout.of(65536, 2);
    g.counters = .{ .d = d, .ptr = 0x20000, .len = 256 };
    g.rank = 1;
    g.world = 2;
    g.plan = .{};
    g.plan.stripes = 2;
    g.max_bytes = 65536;
    g.gathers = 0;
    return g;
}

test "GLM gather post: actual launch retains the fourteen gather arguments, grid class and counters" {
    var d: Driver = .{ .lib = undefined, .api = undefined, .func_name = null };
    d.api.cuLaunchKernel = Seen.launch;
    var g = gather(&d);
    const s: Stream = .{ .d = &d, .handle = null };
    const p: post.Post = .{ .x = 0x40000, .out = 0x40000, .post = 0x50000, .comb = 0x60000, .rows = 3, .dims = 4096, .hc = true };
    Seen.calls = 0;
    try g.gather(s.handle, 0x70000, 0x80000, p.bytes());
    const frozen = [_]u64{ 0x70000, 0x80000, 3072, 1, 0x100000 + g.layout.recv, 0x100000 + g.layout.flags, 0x100000 + g.layout.send, 0x100000 + g.layout.ctrl, g.layout.slot_bytes, 0x20000, 2, 100_000_000, 2, 2 };
    try t.expectEqualSlices(u64, &frozen, Seen.args[0..14]);
    try t.expectEqual(@as(usize, 1), Seen.f);
    try t.expect(try g.gatherPost(s.handle, 0x70000, 0x80000, p));
    try t.expectEqualSlices(u64, &frozen, Seen.args[0..14]);
    try t.expectEqualSlices(u64, &.{ 0x40000, 0x40000, 0x50000, 0x60000, 4096, 1 }, Seen.args[14..20]);
    try t.expectEqual(@as(usize, 2), Seen.f);
    try t.expectEqual(@as(u32, 4), Seen.grid);
    try t.expectEqual(@as(u32, 512), Seen.block);
    try t.expectEqual(@as(u64, 2), g.gathers);
    try t.expectEqual(@as(usize, 2), Seen.calls);
}

test "GLM gather post: old images, non-TP2 groups and oversize calls leave the old path available" {
    var d: Driver = .{ .lib = undefined, .api = undefined, .func_name = null };
    var g = gather(&d);
    var p: post.Post = .{ .x = 0x40000, .out = 0x40000, .rows = 1, .dims = 6144, .hc = false };
    const f = g.post_fn;
    g.post_fn = null;
    try t.expect(!try g.gatherPost(null, 0, 0, p));
    g.post_fn = f;
    g.world = 3;
    try t.expect(!try g.gatherPost(null, 0, 0, p));
    g.world = 2;
    p.rows = 32;
    try t.expect(!try g.gatherPost(null, 0, 0, p));
    try t.expectEqual(@as(u64, 0), g.gathers);
}

test "GLM gather post: malformed post geometry refuses before any launch or division" {
    var d: Driver = .{ .lib = undefined, .api = undefined, .func_name = null };
    var g = gather(&d);
    const good: post.Post = .{ .x = 0x40000, .out = 0x40000, .post = 0x50000, .comb = 0x60000, .rows = 1, .dims = 4096, .hc = true };
    var p = good;
    p.rows = 0;
    try t.expectError(error.BadPostShape, g.gatherPost(null, 0, 0, p));
    p = good;
    p.dims = 7;
    try t.expectError(error.BadPostShape, g.gatherPost(null, 0, 0, p));
    p = good;
    p.comb = 0;
    try t.expectError(error.BadPostShape, g.gatherPost(null, 0, 0, p));
    p = good;
    p.out += 2;
    try t.expectError(error.Misaligned, g.gatherPost(null, 0, 0, p));
    try t.expectEqual(@as(u64, 0), g.gathers);
}

test "RoCE sumF32: in-place launch reuses the fourteen gather arguments and falls back cleanly when ineligible" {
    var d: Driver = .{ .lib = undefined, .api = undefined, .func_name = null };
    d.api.cuLaunchKernel = Seen.launch;
    var g = gather(&d);
    const s: Stream = .{ .d = &d, .handle = null };
    Seen.calls = 0;
    try t.expect(try g.sumF32(s.handle, 0x70000, 32768));
    const want = [_]u64{ 0x70000, 0x70000, 2048, 1, 0x100000 + g.layout.recv, 0x100000 + g.layout.flags, 0x100000 + g.layout.send, 0x100000 + g.layout.ctrl, g.layout.slot_bytes, 0x20000, 1, 100_000_000, 2, 2 };
    try t.expectEqualSlices(u64, &want, Seen.args[0..14]);
    try t.expectEqual(@as(usize, 3), Seen.f);
    try t.expectEqual(@as(u32, 2), Seen.grid);
    try t.expectEqual(@as(u32, 512), Seen.block);
    try t.expectEqual(@as(u64, 1), g.gathers);
    try t.expect(!try g.sumF32(s.handle, 0x70004, 32768)); // misaligned
    try t.expect(!try g.sumF32(s.handle, 0x70000, g.max_bytes + 16)); // oversize
    g.sum_f32_fn = null;
    try t.expect(!try g.sumF32(s.handle, 0x70000, 32768)); // missing kernel
    try t.expectEqual(@as(usize, 1), Seen.calls);
}

test "GLM gather post: striped gather accepts 4096x4096x4 at default 4 MiB cap (16 shards) and raised 64 MiB cap (1 shard)" {
    const bytes: usize = 4096 * 4096 * 4;
    const default_cap: usize = 4096 << 10;
    try t.expectEqual(post.Shards{ .count = 16, .cap = default_cap }, post.shards(bytes, default_cap));
    try t.expectEqual(post.Shards{ .count = 1, .cap = bytes }, post.shards(bytes, bytes));
    try t.expectEqual(post.Shards{ .count = 0, .cap = 0 }, post.shards(bytes + 4, default_cap));

    var d: Driver = .{ .lib = undefined, .api = undefined, .func_name = null };
    d.api.cuLaunchKernel = Seen.launch;
    var g = gather(&d);
    g.max_bytes = default_cap;
    g.layout = Layout.of(default_cap, 2);
    try t.expect(!g.fits(bytes));
    try t.expect(g.fitsStriped(bytes));
    const saved = g.strided_fn;
    g.strided_fn = null;
    try t.expect(!g.fitsStriped(bytes));
    g.strided_fn = saved;

    const s: Stream = .{ .d = &d, .handle = null };
    const recv_base: u64 = 0x1000_0000;
    const send_base: u64 = recv_base + bytes;
    Seen.calls = 0;
    try g.gatherStriped(s.handle, send_base, recv_base, bytes);
    try t.expectEqual(@as(usize, 16), Seen.calls);
    try t.expectEqual(@as(u64, 16), g.gathers);
    try t.expectEqual(@as(usize, 5), Seen.f);
    try t.expectEqual(@as(u32, 8), Seen.grid);
    try t.expectEqual(@as(u32, 512), Seen.block);
    // Final shard (index 15): offsets, 262144 packs (4 MiB), and full rank stride (4194304 packs)
    const last_off: u64 = 15 * default_cap;
    const want_last = [_]u64{ send_base + last_off, recv_base + last_off, default_cap / 16, 1, 0x100000 + g.layout.recv, 0x100000 + g.layout.flags, 0x100000 + g.layout.send, 0x100000 + g.layout.ctrl, g.layout.slot_bytes, 0x20000, 3, 100_000_000, 2, 2, bytes / 16 };
    try t.expectEqualSlices(u64, &want_last, Seen.args[0..15]);

    // Non-divisible size (5 MiB at 4 MiB cap): 2 shards, tail shard carries 1 MiB with 5 MiB rank stride
    const uneven: usize = 5 * (1024 << 10);
    Seen.calls = 0;
    try g.gatherStriped(s.handle, send_base, recv_base, uneven);
    try t.expectEqual(@as(usize, 2), Seen.calls);
    try t.expectEqual(@as(u64, send_base + default_cap), Seen.args[0]);
    try t.expectEqual(@as(u64, recv_base + default_cap), Seen.args[1]);
    try t.expectEqual(@as(u64, (1024 << 10) / 16), Seen.args[2]);
    try t.expectEqual(@as(u64, uneven / 16), Seen.args[14]);

    // Raised cap (TF_ROCE_MAX_KB=65536): single-shot roce_gather (14 args, 1 shard)
    g.max_bytes = bytes;
    g.layout = Layout.of(bytes, 2);
    try t.expect(g.fits(bytes));
    try t.expect(g.fitsStriped(bytes));
    Seen.calls = 0;
    try g.gatherStriped(s.handle, send_base, recv_base, bytes);
    try t.expectEqual(@as(usize, 1), Seen.calls);
    try t.expectEqual(@as(usize, 1), Seen.f);
    try t.expectEqual(@as(u64, send_base), Seen.args[0]);
    try t.expectEqual(@as(u64, recv_base), Seen.args[1]);
    try t.expectEqual(@as(u64, bytes / 16), Seen.args[2]);
    try t.expectEqual(@as(u32, 8), Seen.grid);
}
