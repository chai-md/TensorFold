//! The common EXL3 prompt path, after @BobClawblaw's #976 design and MiaAI-Lab's transposed kernels.
const std = @import("std");
const ex = @import("exl3_experts.zig");
const launch = @import("launch.zig");
const grouped = @import("grouped.zig");
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;

pub const tile = 64;
pub const tile_w80 = 80;
pub const tile_v2 = 128;
pub const tile_w128 = 128;
pub const Scratch = struct { xg: u64, xu: u64, xd: u64, rows: usize, slots: usize };

/// Dynamic shared memory bytes for exl3p_w128 and exl3p_w128_rot (matches tsmem_bytes_w128<K2>() in exl3_prompt.cuh).
pub fn smemBytesW128(k2: u32) u32 {
    const stage: u32 = 128 * 64 + 8 * 2 * (4 * k2) * 4;
    const pipe: u32 = 4 * stage;
    const ep: u32 = 32 * 132 * 4;
    return @max(pipe, ep);
}

/// Estimated weight bytes read per routed item (gate + up + down), in bytes.
pub fn estItemWeightBytes(l: ex.Layer) u64 {
    const w = widths(l);
    const k2_gu: u64 = if (w.gu != 0) w.gu else 8;
    const k2_d: u64 = if (w.d != 0) w.d else 8;
    const gu: u64 = @as(u64, l.dims) * @as(u64, l.width) * k2_gu / 16;
    const dn: u64 = @as(u64, l.width) * @as(u64, l.dims) * k2_d / 16;
    return 2 * gu + dn;
}

const StatsState = struct {
    step_calls: u64 = 0,
    step_rows: u64 = 0,
    step_items: u64 = 0,
    step_raw_items: u64 = 0,
    step_weight_bytes: u64 = 0,
    cum_calls: u64 = 0,
    cum_paired_calls: u64 = 0,
    cum_rows: u64 = 0,
    cum_items: u64 = 0,
    cum_weight_bytes: u64 = 0,
    last_rows: usize = 0,
    last_paired: bool = false,
    last_shx: bool = false,
    last_fused_rot: bool = false,
    last_tile: usize = 0,
    last_mode: []const u8 = "base",
};
var stats_state: StatsState = .{};

fn flushStats(st: *StatsState) void {
    if (st.step_calls == 0) return;
    const avg_items = @as(f64, @floatFromInt(st.step_items)) / @as(f64, @floatFromInt(st.step_calls));
    const step_gb = @as(f64, @floatFromInt(st.step_weight_bytes)) / 1e9;
    const cum_gb = @as(f64, @floatFromInt(st.cum_weight_bytes)) / 1e9;
    std.log.info("exl3_stats step: mode={s} paired={any} shx={any} fused_rot={any} tile={d} rows={d} calls={d} items={d} ({d:.1}/layer) raw_items={d} est_weight_gb={d:.3} | cum_calls={d} cum_paired={d} cum_items={d} cum_weight_gb={d:.3}", .{
        st.last_mode,
        st.last_paired,
        st.last_shx,
        st.last_fused_rot,
        st.last_tile,
        st.last_rows,
        st.step_calls,
        st.step_items,
        avg_items,
        st.step_raw_items,
        step_gb,
        st.cum_calls,
        st.cum_paired_calls,
        st.cum_items,
        cum_gb,
    });
    st.step_calls = 0;
    st.step_rows = 0;
    st.step_items = 0;
    st.step_raw_items = 0;
    st.step_weight_bytes = 0;
}

fn recordStats(s: Stream, p: grouped.Plan, l: ex.Layer, rows: usize, item_tile: usize, skip: ?usize, paired: bool, mode: []const u8, fused_rot: bool) void {
    var raw_i32: i32 = 0;
    if (s.d.api.cuMemcpyDtoHAsync_v2(&raw_i32, p.counts, 4, s.handle) != 0) return;
    s.synchronize() catch return;
    const raw: u64 = if (raw_i32 > 0) @intCast(raw_i32) else 0;
    const skipped: u64 = if (skip != null) (rows + item_tile - 1) / item_tile else 0;
    const routed: u64 = if (raw > skipped) raw - skipped else 0;
    const wbytes: u64 = routed * estItemWeightBytes(l);
    const st = &stats_state;
    if (st.step_calls > 0 and (rows != st.last_rows or paired != st.last_paired)) flushStats(st);
    st.last_rows = rows;
    st.last_paired = paired;
    st.last_shx = l.shared_input;
    st.last_fused_rot = fused_rot;
    st.last_tile = item_tile;
    st.last_mode = mode;
    st.step_calls += 1;
    st.step_rows += rows;
    st.step_items += routed;
    st.step_raw_items += raw;
    st.step_weight_bytes += wbytes;
    st.cum_calls += 1;
    if (paired) st.cum_paired_calls += 1;
    st.cum_rows += rows;
    st.cum_items += routed;
    st.cum_weight_bytes += wbytes;
    if (st.cum_calls == 1 or st.step_calls == 42) flushStats(st);
}

/// Dynamic shared memory bytes for exl3p_w80 (matches tsmem_bytes_w80<XR, K2, IS_DOWN>() in exl3_prompt.cuh).
pub fn smemBytesW80(k2: u32, shx: bool, is_down: bool) u32 {
    const xr: u32 = if (shx or is_down) 80 else 160;
    const ps: u32 = if (xr == 80) 4 else 3;
    const stage: u32 = xr * 64 + 16 * 2 * (4 * k2) * 4;
    const pipe: u32 = ps * stage;
    const ep: u32 = if (is_down) 32 * 260 * 4 else 2 * 32 * 132 * 4;
    return @max(pipe, ep);
}

/// Dynamic shared memory bytes for exl3p_v2 (matches tsmem_bytes_v2<XR, K2>() in exl3_prompt.cuh).
pub fn smemBytesV2(k2: u32, shx: bool) u32 {
    const xr: u32 = if (shx) 128 else 256;
    const stage: u32 = xr * 64 + 16 * 2 * (4 * k2) * 4;
    const pipe: u32 = 4 * stage;
    const ep: u32 = 2 * 32 * 132 * 4;
    const dn: u32 = 32 * 260 * 4;
    return @max(pipe, @max(ep, dn));
}
/// A group's verified half-bit width: its own field, else uniform_k2; 0 when unverified or the two disagree.
fn verified(group: u32, uniform: u32) u32 {
    if (group == 0) return uniform;
    return if (uniform == 0 or uniform == group) group else 0;
}
/// The verified widths of gate/up and of down (0: unverified); the prompt kernels take 6 (3 bits) and 8 (4 bits).
pub fn widths(l: ex.Layer) struct { gu: u32, d: u32 } {
    return .{ .gu = verified(l.uniform_k2_gu, l.uniform_k2), .d = verified(l.uniform_k2_d, l.uniform_k2) };
}
fn built(k2: u32) bool {
    return k2 == 6 or k2 == 8;
}
/// The mixed kernels' widths (Kernels.gateup_m and down_m): 2, 3 and 4 bits, a bit each in mixed_built.
const mixed_widths = [_]u5{ 4, 6, 8 };
const mixed_built: u32 = 1 << 4 | 1 << 6 | 1 << 8;
/// A projection's widths a launch each (mixed: Layer.mixed_gu or mixed_d) when not one verified width.
fn builtMixed(mask: u32) bool {
    return mask != 0 and mask & ~mixed_built == 0;
}
pub fn eligible(l: ex.Layer) bool {
    const w = widths(l);
    const gu = built(w.gu) or builtMixed(l.mixed_gu);
    const d = built(w.d) or builtMixed(l.mixed_d);
    return l.codebook == .mcg and gu and d and l.gu_stride == 0 and l.dims > 0 and l.width > 0 and l.dims % 256 == 0 and l.width % 128 == 0 and (l.act_mode == 0 or l.act_mode == 1);
}
fn mul(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch error.Exl3Shape;
}
fn add(a: usize, b: usize) !usize {
    return std.math.add(usize, a, b) catch error.Exl3Shape;
}
fn aligned(n: usize) !usize {
    return (try add(n, 255)) / 256 * 256;
}
fn sizes(l: ex.Layer, rows: usize, slots: usize) ![3]usize {
    if (!eligible(l) or rows == 0 or slots == 0 or slots > 32 or l.experts == 0 or l.experts > grouped.max_experts) return error.Exl3Shape;
    const pairs = try mul(rows, slots);
    if (pairs > std.math.maxInt(i32) or l.dims > std.math.maxInt(i32) or l.width > std.math.maxInt(i32)) return error.Exl3Shape;
    const rotated = try aligned(try mul(try mul(if (l.shared_input) rows else pairs, l.dims), 2));
    return .{ rotated, if (l.shared_input) 0 else rotated, try aligned(try mul(try mul(pairs, l.width), 2)) };
}
pub fn bytes(l: ex.Layer, rows: usize, slots: usize) !usize {
    const ns = try sizes(l, rows, slots);
    var sum: usize = 0;
    for (ns) |n| sum = try add(sum, n);
    return sum;
}
pub fn scratch(base: u64, l: ex.Layer, rows: usize, slots: usize) !Scratch {
    const ns = try sizes(l, rows, slots);
    const total = try bytes(l, rows, slots);
    _ = std.math.add(u64, base, total) catch return error.Exl3Shape;
    return .{ .xg = base, .xu = if (l.shared_input) base else base + ns[0], .xd = base + ns[0] + ns[1], .rows = rows, .slots = slots };
}
fn go(f: Function, s: Stream, grid: [3]usize, threads: u32, values: anytype) !void {
    try goShared(f, s, grid, threads, 0, values);
}
fn goShared(f: Function, s: Stream, grid: [3]usize, threads: u32, shared: u32, values: anytype) !void {
    try goSharedPdl(f, s, grid, threads, shared, false, values);
}
fn goSharedPdl(f: Function, s: Stream, grid: [3]usize, threads: u32, shared: u32, pdl: bool, values: anytype) !void {
    var args: launch.Args = .{};
    inline for (values) |v| args.add(v);
    try launch.launch(f, .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = threads }, .shared = shared, .pdl = pdl }, s, &args);
}
fn i(n: usize) i32 {
    return @intCast(n);
}
pub const Kernels = struct {
    rotate: Function,
    gateup: Function, // 4-bit gate and up
    down: Function, // 4-bit down
    gateup_k6: Function, // 3-bit gate and up, gateup's arguments
    down_k6: Function, // 3-bit down, down's arguments
    gateup_m: [3]Function, // mixed widths at 2, 3 and 4 bits: gateup's arguments, then the per-expert widths
    down_m: [3]Function,
    exl3p: bool = false, // TF_GLM_EXL3P=1: 1.3.5 exl3p fast-path kernels (default off until verified)
    exl3p_v2: bool = false, // TF_GLM_EXL3P_V2=1: 128-member 16-warp exl3p_v2 kernels (default off)
    exl3p_w80: bool = false, // TF_GLM_EXL3P_W80=1: 80-member 8-warp 2-CTA/SM exl3p_w80 kernels (default off)
    exl3p_w128: bool = false, // TF_GLM_EXL3P_W128=1: 128-member 8-warp 2-CTA/SM exl3p_w128 kernels (default off)
    exl3p_fused_rot: bool = false, // TF_GLM_EXL3P_FUSED_ROT=1: fuse rot_in into w128 gateup when !shared_input (default off)
    pdl: bool = false, // TF_GLM_PDL: enable programmatic dependent launch on w128 kernels
    stats: bool = false, // TF_GLM_EXL3_STATS=1: log routed item count and estimated weight traffic (default off)
    gateup_fast: Function = undefined,
    down_fast: Function = undefined,
    gateup_k6_fast: Function = undefined,
    down_k6_fast: Function = undefined,
    gateup_m_fast: [3]Function = undefined,
    down_m_fast: [3]Function = undefined,
    gateup_v2: Function = undefined,
    gateup_v2_shx: Function = undefined,
    down_v2: Function = undefined,
    gateup_k6_v2: Function = undefined,
    gateup_k6_v2_shx: Function = undefined,
    down_k6_v2: Function = undefined,
    gateup_m_v2: [3]Function = undefined,
    gateup_m_v2_shx: [3]Function = undefined,
    down_m_v2: [3]Function = undefined,
    gateup_w80: Function = undefined,
    gateup_w80_shx: Function = undefined,
    down_w80: Function = undefined,
    gateup_k6_w80: Function = undefined,
    gateup_k6_w80_shx: Function = undefined,
    down_k6_w80: Function = undefined,
    gateup_m_w80: [3]Function = undefined,
    gateup_m_w80_shx: [3]Function = undefined,
    down_m_w80: [3]Function = undefined,
    gateup_w128: Function = undefined,
    down_w128: Function = undefined,
    gateup_k6_w128: Function = undefined,
    down_k6_w128: Function = undefined,
    gateup_m_w128: [3]Function = undefined,
    down_m_w128: [3]Function = undefined,
    gateup_w128_rot: Function = undefined,
    gateup_k6_w128_rot: Function = undefined,
    gateup_m_w128_rot: [3]Function = undefined,
    pub fn resolve(mod: Module) !Kernels {
        var k: Kernels = .{
            .rotate = try mod.function("tf_exl3_prompt_rotate"),
            .gateup = try mod.function("tf_exl3_prompt_gu"),
            .down = try mod.function("tf_exl3_prompt_down"),
            .gateup_k6 = try mod.function("tf_exl3_prompt_gu_k6"),
            .down_k6 = try mod.function("tf_exl3_prompt_down_k6"),
            .gateup_m = .{ try mod.function("tf_exl3_prompt_gu_m4"), try mod.function("tf_exl3_prompt_gu_m6"), try mod.function("tf_exl3_prompt_gu_m8") },
            .down_m = .{ try mod.function("tf_exl3_prompt_down_m4"), try mod.function("tf_exl3_prompt_down_m6"), try mod.function("tf_exl3_prompt_down_m8") },
            .gateup_fast = try mod.function("tf_exl3p_prompt_gu"),
            .down_fast = try mod.function("tf_exl3p_prompt_down"),
            .gateup_k6_fast = try mod.function("tf_exl3p_prompt_gu_k6"),
            .down_k6_fast = try mod.function("tf_exl3p_prompt_down_k6"),
            .gateup_m_fast = .{ try mod.function("tf_exl3p_prompt_gu_m4"), try mod.function("tf_exl3p_prompt_gu_m6"), try mod.function("tf_exl3p_prompt_gu_m8") },
            .down_m_fast = .{ try mod.function("tf_exl3p_prompt_down_m4"), try mod.function("tf_exl3p_prompt_down_m6"), try mod.function("tf_exl3p_prompt_down_m8") },
            .gateup_v2 = try mod.function("tf_exl3p2_prompt_gu"),
            .gateup_v2_shx = try mod.function("tf_exl3p2_prompt_gu_shx"),
            .down_v2 = try mod.function("tf_exl3p2_prompt_down"),
            .gateup_k6_v2 = try mod.function("tf_exl3p2_prompt_gu_k6"),
            .gateup_k6_v2_shx = try mod.function("tf_exl3p2_prompt_gu_k6_shx"),
            .down_k6_v2 = try mod.function("tf_exl3p2_prompt_down_k6"),
            .gateup_m_v2 = .{ try mod.function("tf_exl3p2_prompt_gu_m4"), try mod.function("tf_exl3p2_prompt_gu_m6"), try mod.function("tf_exl3p2_prompt_gu_m8") },
            .gateup_m_v2_shx = .{ try mod.function("tf_exl3p2_prompt_gu_m4_shx"), try mod.function("tf_exl3p2_prompt_gu_m6_shx"), try mod.function("tf_exl3p2_prompt_gu_m8_shx") },
            .down_m_v2 = .{ try mod.function("tf_exl3p2_prompt_down_m4"), try mod.function("tf_exl3p2_prompt_down_m6"), try mod.function("tf_exl3p2_prompt_down_m8") },
            .gateup_w80 = try mod.function("tf_exl3pw_prompt_gu"),
            .gateup_w80_shx = try mod.function("tf_exl3pw_prompt_gu_shx"),
            .down_w80 = try mod.function("tf_exl3pw_prompt_down"),
            .gateup_k6_w80 = try mod.function("tf_exl3pw_prompt_gu_k6"),
            .gateup_k6_w80_shx = try mod.function("tf_exl3pw_prompt_gu_k6_shx"),
            .down_k6_w80 = try mod.function("tf_exl3pw_prompt_down_k6"),
            .gateup_m_w80 = .{ try mod.function("tf_exl3pw_prompt_gu_m4"), try mod.function("tf_exl3pw_prompt_gu_m6"), try mod.function("tf_exl3pw_prompt_gu_m8") },
            .gateup_m_w80_shx = .{ try mod.function("tf_exl3pw_prompt_gu_m4_shx"), try mod.function("tf_exl3pw_prompt_gu_m6_shx"), try mod.function("tf_exl3pw_prompt_gu_m8_shx") },
            .down_m_w80 = .{ try mod.function("tf_exl3pw_prompt_down_m4"), try mod.function("tf_exl3pw_prompt_down_m6"), try mod.function("tf_exl3pw_prompt_down_m8") },
            .gateup_w128 = try mod.function("tf_exl3p128_prompt_gu"),
            .down_w128 = try mod.function("tf_exl3p128_prompt_down"),
            .gateup_k6_w128 = try mod.function("tf_exl3p128_prompt_gu_k6"),
            .down_k6_w128 = try mod.function("tf_exl3p128_prompt_down_k6"),
            .gateup_m_w128 = .{ try mod.function("tf_exl3p128_prompt_gu_m4"), try mod.function("tf_exl3p128_prompt_gu_m6"), try mod.function("tf_exl3p128_prompt_gu_m8") },
            .down_m_w128 = .{ try mod.function("tf_exl3p128_prompt_down_m4"), try mod.function("tf_exl3p128_prompt_down_m6"), try mod.function("tf_exl3p128_prompt_down_m8") },
            .gateup_w128_rot = try mod.function("tf_exl3p128_prompt_gu_rot"),
            .gateup_k6_w128_rot = try mod.function("tf_exl3p128_prompt_gu_rot_k6"),
            .gateup_m_w128_rot = .{ try mod.function("tf_exl3p128_prompt_gu_rot_m4"), try mod.function("tf_exl3p128_prompt_gu_rot_m6"), try mod.function("tf_exl3p128_prompt_gu_rot_m8") },
        };
        try k.gateup_v2.allowDynamicShared(smemBytesV2(8, false));
        try k.gateup_v2_shx.allowDynamicShared(smemBytesV2(8, true));
        try k.down_v2.allowDynamicShared(smemBytesV2(8, true));
        try k.gateup_k6_v2.allowDynamicShared(smemBytesV2(6, false));
        try k.gateup_k6_v2_shx.allowDynamicShared(smemBytesV2(6, true));
        try k.down_k6_v2.allowDynamicShared(smemBytesV2(6, true));
        inline for (mixed_widths, 0..) |k2, idx| {
            try k.gateup_m_v2[idx].allowDynamicShared(smemBytesV2(k2, false));
            try k.gateup_m_v2_shx[idx].allowDynamicShared(smemBytesV2(k2, true));
            try k.down_m_v2[idx].allowDynamicShared(smemBytesV2(k2, true));
        }
        try k.gateup_w80.allowDynamicShared(smemBytesW80(8, false, false));
        try k.gateup_w80_shx.allowDynamicShared(smemBytesW80(8, true, false));
        try k.down_w80.allowDynamicShared(smemBytesW80(8, true, true));
        try k.gateup_k6_w80.allowDynamicShared(smemBytesW80(6, false, false));
        try k.gateup_k6_w80_shx.allowDynamicShared(smemBytesW80(6, true, false));
        try k.down_k6_w80.allowDynamicShared(smemBytesW80(6, true, true));
        inline for (mixed_widths, 0..) |k2, idx| {
            try k.gateup_m_w80[idx].allowDynamicShared(smemBytesW80(k2, false, false));
            try k.gateup_m_w80_shx[idx].allowDynamicShared(smemBytesW80(k2, true, false));
            try k.down_m_w80[idx].allowDynamicShared(smemBytesW80(k2, true, true));
        }
        try k.gateup_w128.allowDynamicShared(smemBytesW128(8));
        try k.down_w128.allowDynamicShared(smemBytesW128(8));
        try k.gateup_k6_w128.allowDynamicShared(smemBytesW128(6));
        try k.down_k6_w128.allowDynamicShared(smemBytesW128(6));
        try k.gateup_w128_rot.allowDynamicShared(smemBytesW128(8));
        try k.gateup_k6_w128_rot.allowDynamicShared(smemBytesW128(6));
        inline for (mixed_widths, 0..) |k2, idx| {
            try k.gateup_m_w128[idx].allowDynamicShared(smemBytesW128(k2));
            try k.down_m_w128[idx].allowDynamicShared(smemBytesW128(k2));
            try k.gateup_m_w128_rot[idx].allowDynamicShared(smemBytesW128(k2));
        }
        return k;
    }
    /// `skip` is the shared expert's id, equal to the routed count; its output slot stays owned by the caller.
    pub fn run(k: Kernels, e: *const ex.Experts, router: grouped.Router, s: Stream, l: ex.Layer, x: u64, stride: usize, picks: u64, rows: usize, sc: Scratch, p: grouped.Plan, y: u64, skip: ?usize, yrow: usize) !void {
        if (!eligible(l) or rows == 0 or rows > sc.rows or stride < l.dims or stride > std.math.maxInt(i32)) return error.Exl3Shape;
        if ((k.exl3p or k.exl3p_v2 or k.exl3p_w80 or k.exl3p_w128) and (y % 16 != 0 or sc.xd % 8 != 0)) return error.Exl3Shape;
        _ = try bytes(l, rows, sc.slots);
        if (skip) |id| if (id != l.experts or l.experts == grouped.max_experts) return error.Exl3Shape;
        const count = l.experts + @intFromBool(skip != null);
        const skip_id: i32 = if (skip) |id| i(id) else -1;
        const pairs = rows * sc.slots;
        const w = widths(l);
        const use_w128 = k.exl3p_w128 and l.act_mode == 0;
        const use_fused_rot = use_w128 and k.exl3p_fused_rot and !l.shared_input and x % 8 == 0;
        const item_tile: usize = if (use_w128) tile_w128 else if (k.exl3p_w80) tile_w80 else if (k.exl3p_v2) tile_v2 else tile;
        try router.route(s, picks, pairs, count, item_tile, p);
        if (!use_fused_rot) {
            if (l.shared_input) {
                try go(k.rotate, s, .{ rows, l.dims / 128, 1 }, 32, .{ x, i(stride), l.suh_g, sc.xg, i(l.dims) });
            } else {
                var args: launch.Args = .{};
                inline for (.{ x, i(stride), @as(i32, @backingInt(ex.DType.bf16)), picks, l.suh_g, l.suh_u, sc.xg, sc.xu, i(l.dims), i(sc.slots), i(l.experts) }) |v| args.add(v);
                try launch.launch(e.rot_in, .{ .grid = .{ .x = @intCast(pairs), .y = @intCast(l.dims / 128), .z = 2 }, .block = .{ .x = 32 } }, s, &args);
            }
        }
        const items = grouped.maxItems(pairs, count, item_tile);
        const gu = .{ sc.xg, sc.xu, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, i(l.dims), i(l.width), i(if (l.shared_input) sc.slots else 1), l.limit, l.act_mode, skip_id };
        if (use_w128) {
            if (use_fused_rot) {
                const gu_rot = .{ x, @as(u64, 0), i(stride), @as(i32, 0), i(sc.slots), l.suh_g, l.suh_u, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, i(l.dims), i(l.width), l.limit, l.act_mode, skip_id };
                if (built(w.gu)) {
                    const f = if (w.gu == 6) k.gateup_k6_w128_rot else k.gateup_w128_rot;
                    try goSharedPdl(f, s, .{ l.width / 128, items, 1 }, 256, smemBytesW128(w.gu), k.pdl, gu_rot);
                } else for (k.gateup_m_w128_rot, mixed_widths) |f, k2| {
                    if (l.mixed_gu & @as(u32, 1) << k2 != 0) try goSharedPdl(f, s, .{ l.width / 128, items, 1 }, 256, smemBytesW128(k2), k.pdl, gu_rot ++ .{l.gate_k2});
                }
            } else {
                if (built(w.gu)) {
                    const f = if (w.gu == 6) k.gateup_k6_w128 else k.gateup_w128;
                    try goSharedPdl(f, s, .{ l.width / 128, items, 1 }, 256, smemBytesW128(w.gu), k.pdl, gu);
                } else for (k.gateup_m_w128, mixed_widths) |f, k2| {
                    if (l.mixed_gu & @as(u32, 1) << k2 != 0) try goSharedPdl(f, s, .{ l.width / 128, items, 1 }, 256, smemBytesW128(k2), k.pdl, gu ++ .{l.gate_k2});
                }
            }
            const dn128 = .{ sc.xd, l.down, p.items, p.counts, p.members, l.svh_d, y, @as(u64, 0), @as(i32, 0), i(l.width), i(l.dims), skip_id, i(sc.slots), i(yrow) };
            if (built(w.d)) {
                try goSharedPdl(if (w.d == 6) k.down_k6_w128 else k.down_w128, s, .{ l.dims / 128, items, 1 }, 256, smemBytesW128(w.d), k.pdl, dn128);
            } else for (k.down_m_w128, mixed_widths) |f, k2| {
                if (l.mixed_d & @as(u32, 1) << k2 != 0) try goSharedPdl(f, s, .{ l.dims / 128, items, 1 }, 256, smemBytesW128(k2), k.pdl, dn128 ++ .{l.down_k2});
            }
            if (k.stats) recordStats(s, p, l, rows, item_tile, skip, false, "w128", use_fused_rot);
            return;
        }
        if (k.exl3p_w80) {
            if (built(w.gu)) {
                const f = if (w.gu == 6) (if (l.shared_input) k.gateup_k6_w80_shx else k.gateup_k6_w80) else (if (l.shared_input) k.gateup_w80_shx else k.gateup_w80);
                try goShared(f, s, .{ l.width / 128, items, 1 }, 256, smemBytesW80(w.gu, l.shared_input, false), gu);
            } else for (if (l.shared_input) k.gateup_m_w80_shx else k.gateup_m_w80, mixed_widths) |f, k2| {
                if (l.mixed_gu & @as(u32, 1) << k2 != 0) try goShared(f, s, .{ l.width / 128, items, 1 }, 256, smemBytesW80(k2, l.shared_input, false), gu ++ .{l.gate_k2});
            }
            const dn = .{ sc.xd, l.down, p.items, p.counts, p.members, l.svh_d, y, i(l.width), i(l.dims), skip_id, i(sc.slots), i(yrow) };
            if (built(w.d)) {
                try goShared(if (w.d == 6) k.down_k6_w80 else k.down_w80, s, .{ l.dims / 256, items, 1 }, 256, smemBytesW80(w.d, true, true), dn);
            } else for (k.down_m_w80, mixed_widths) |f, k2| {
                if (l.mixed_d & @as(u32, 1) << k2 != 0) try goShared(f, s, .{ l.dims / 256, items, 1 }, 256, smemBytesW80(k2, true, true), dn ++ .{l.down_k2});
            }
            if (k.stats) recordStats(s, p, l, rows, item_tile, skip, false, "w80", false);
            return;
        }
        if (k.exl3p_v2) {
            if (built(w.gu)) {
                const f = if (w.gu == 6) (if (l.shared_input) k.gateup_k6_v2_shx else k.gateup_k6_v2) else (if (l.shared_input) k.gateup_v2_shx else k.gateup_v2);
                try goShared(f, s, .{ l.width / 128, items, 1 }, 512, smemBytesV2(w.gu, l.shared_input), gu);
            } else for (if (l.shared_input) k.gateup_m_v2_shx else k.gateup_m_v2, mixed_widths) |f, k2| {
                if (l.mixed_gu & @as(u32, 1) << k2 != 0) try goShared(f, s, .{ l.width / 128, items, 1 }, 512, smemBytesV2(k2, l.shared_input), gu ++ .{l.gate_k2});
            }
            const dn2 = .{ sc.xd, l.down, p.items, p.counts, p.members, l.svh_d, y, @as(u64, 0), @as(i32, 0), i(l.width), i(l.dims), skip_id, i(sc.slots), i(yrow) };
            if (built(w.d)) {
                try goShared(if (w.d == 6) k.down_k6_v2 else k.down_v2, s, .{ l.dims / 256, items, 1 }, 512, smemBytesV2(w.d, true), dn2);
            } else for (k.down_m_v2, mixed_widths) |f, k2| {
                if (l.mixed_d & @as(u32, 1) << k2 != 0) try goShared(f, s, .{ l.dims / 256, items, 1 }, 512, smemBytesV2(k2, true), dn2 ++ .{l.down_k2});
            }
            if (k.stats) recordStats(s, p, l, rows, item_tile, skip, false, "v2", false);
            return;
        }
        const gu_f = if (k.exl3p) k.gateup_fast else k.gateup;
        const gu_k6_f = if (k.exl3p) k.gateup_k6_fast else k.gateup_k6;
        const gu_m_f = if (k.exl3p) k.gateup_m_fast else k.gateup_m;
        if (built(w.gu)) {
            try go(if (w.gu == 6) gu_k6_f else gu_f, s, .{ l.width / 128, items, 1 }, 256, gu);
        } else for (gu_m_f, mixed_widths) |f, k2| { // a launch a width the layer has
            if (l.mixed_gu & @as(u32, 1) << k2 != 0) try go(f, s, .{ l.width / 128, items, 1 }, 256, gu ++ .{l.gate_k2});
        }
        const dn = .{ sc.xd, l.down, p.items, p.counts, p.members, l.svh_d, y, i(l.width), i(l.dims), skip_id, i(sc.slots), i(yrow) };
        const dn_f = if (k.exl3p) k.down_fast else k.down;
        const dn_k6_f = if (k.exl3p) k.down_k6_fast else k.down_k6;
        const dn_m_f = if (k.exl3p) k.down_m_fast else k.down_m;
        if (built(w.d)) {
            try go(if (w.d == 6) dn_k6_f else dn_f, s, .{ l.dims / 256, items, 1 }, 256, dn);
        } else for (dn_m_f, mixed_widths) |f, k2| {
            if (l.mixed_d & @as(u32, 1) << k2 != 0) try go(f, s, .{ l.dims / 256, items, 1 }, 256, dn ++ .{l.down_k2});
        }
        if (k.stats) recordStats(s, p, l, rows, item_tile, skip, false, if (k.exl3p) "exl3p" else "base", false);
    }

    /// Joint two-chunk prompt EXL3 pass on exl3p_w128 (256 threads / 2 CTA/SM, tile=128) or exl3p_v2 (tile=128):
    /// routes `ra + rb` rows once, reads every expert once, and scatters down outputs directly into `ya` and `yb`.
    pub fn runPair(k: Kernels, e: *const ex.Experts, router: grouped.Router, s: Stream, l: ex.Layer, xa: u64, xb: u64, stride: usize, picks: u64, ra: usize, rb: usize, sc: Scratch, p: grouped.Plan, ya: u64, yb: u64, skip: ?usize, yrow: usize) !void {
        const rows = ra + rb;
        const use_w128 = k.exl3p_w128 and l.act_mode == 0;
        if ((!use_w128 and !k.exl3p_v2) or !eligible(l) or ra == 0 or rb == 0 or rows > sc.rows or stride < l.dims or stride > std.math.maxInt(i32)) return error.Exl3Shape;
        if (ya % 16 != 0 or yb % 16 != 0 or sc.xd % 8 != 0) return error.Exl3Shape;
        _ = try bytes(l, rows, sc.slots);
        if (skip) |id| if (id != l.experts or l.experts == grouped.max_experts) return error.Exl3Shape;
        const count = l.experts + @intFromBool(skip != null);
        const skip_id: i32 = if (skip) |id| i(id) else -1;
        const pa = ra * sc.slots;
        const pb = rb * sc.slots;
        const pairs = pa + pb;
        const w = widths(l);
        const use_fused_rot = use_w128 and k.exl3p_fused_rot and !l.shared_input and xa % 8 == 0 and xb % 8 == 0;
        try router.route(s, picks, pairs, count, tile_w128, p);
        if (!use_fused_rot) {
            if (l.shared_input) {
                try go(k.rotate, s, .{ ra, l.dims / 128, 1 }, 32, .{ xa, i(stride), l.suh_g, sc.xg, i(l.dims) });
                try go(k.rotate, s, .{ rb, l.dims / 128, 1 }, 32, .{ xb, i(stride), l.suh_g, sc.xg + ra * l.dims * 2, i(l.dims) });
            } else {
                var aa: launch.Args = .{};
                inline for (.{ xa, i(stride), @as(i32, @backingInt(ex.DType.bf16)), picks, l.suh_g, l.suh_u, sc.xg, sc.xu, i(l.dims), i(sc.slots), i(l.experts) }) |v| aa.add(v);
                try launch.launch(e.rot_in, .{ .grid = .{ .x = @intCast(pa), .y = @intCast(l.dims / 128), .z = 2 }, .block = .{ .x = 32 } }, s, &aa);
                var ab: launch.Args = .{};
                inline for (.{ xb, i(stride), @as(i32, @backingInt(ex.DType.bf16)), picks + pa * 4, l.suh_g, l.suh_u, sc.xg + pa * l.dims * 2, sc.xu + pa * l.dims * 2, i(l.dims), i(sc.slots), i(l.experts) }) |v| ab.add(v);
                try launch.launch(e.rot_in, .{ .grid = .{ .x = @intCast(pb), .y = @intCast(l.dims / 128), .z = 2 }, .block = .{ .x = 32 } }, s, &ab);
            }
        }
        const items = grouped.maxItems(pairs, count, tile_w128);
        const gu = .{ sc.xg, sc.xu, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, i(l.dims), i(l.width), i(if (l.shared_input) sc.slots else 1), l.limit, l.act_mode, skip_id };
        const dn2 = .{ sc.xd, l.down, p.items, p.counts, p.members, l.svh_d, ya, yb, i(pa), i(l.width), i(l.dims), skip_id, i(sc.slots), i(yrow) };
        if (use_w128) {
            if (use_fused_rot) {
                const gu_rot = .{ xa, xb, i(stride), i(pa), i(sc.slots), l.suh_g, l.suh_u, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, i(l.dims), i(l.width), l.limit, l.act_mode, skip_id };
                if (built(w.gu)) {
                    const f = if (w.gu == 6) k.gateup_k6_w128_rot else k.gateup_w128_rot;
                    try goSharedPdl(f, s, .{ l.width / 128, items, 1 }, 256, smemBytesW128(w.gu), k.pdl, gu_rot);
                } else for (k.gateup_m_w128_rot, mixed_widths) |f, k2| {
                    if (l.mixed_gu & @as(u32, 1) << k2 != 0) try goSharedPdl(f, s, .{ l.width / 128, items, 1 }, 256, smemBytesW128(k2), k.pdl, gu_rot ++ .{l.gate_k2});
                }
            } else {
                if (built(w.gu)) {
                    const f = if (w.gu == 6) k.gateup_k6_w128 else k.gateup_w128;
                    try goSharedPdl(f, s, .{ l.width / 128, items, 1 }, 256, smemBytesW128(w.gu), k.pdl, gu);
                } else for (k.gateup_m_w128, mixed_widths) |f, k2| {
                    if (l.mixed_gu & @as(u32, 1) << k2 != 0) try goSharedPdl(f, s, .{ l.width / 128, items, 1 }, 256, smemBytesW128(k2), k.pdl, gu ++ .{l.gate_k2});
                }
            }
            if (built(w.d)) {
                try goSharedPdl(if (w.d == 6) k.down_k6_w128 else k.down_w128, s, .{ l.dims / 128, items, 1 }, 256, smemBytesW128(w.d), k.pdl, dn2);
            } else for (k.down_m_w128, mixed_widths) |f, k2| {
                if (l.mixed_d & @as(u32, 1) << k2 != 0) try goSharedPdl(f, s, .{ l.dims / 128, items, 1 }, 256, smemBytesW128(k2), k.pdl, dn2 ++ .{l.down_k2});
            }
            if (k.stats) recordStats(s, p, l, rows, tile_w128, skip, true, "w128", use_fused_rot);
            return;
        }
        if (built(w.gu)) {
            const f = if (w.gu == 6) (if (l.shared_input) k.gateup_k6_v2_shx else k.gateup_k6_v2) else (if (l.shared_input) k.gateup_v2_shx else k.gateup_v2);
            try goShared(f, s, .{ l.width / 128, items, 1 }, 512, smemBytesV2(w.gu, l.shared_input), gu);
        } else for (if (l.shared_input) k.gateup_m_v2_shx else k.gateup_m_v2, mixed_widths) |f, k2| {
            if (l.mixed_gu & @as(u32, 1) << k2 != 0) try goShared(f, s, .{ l.width / 128, items, 1 }, 512, smemBytesV2(k2, l.shared_input), gu ++ .{l.gate_k2});
        }
        if (built(w.d)) {
            try goShared(if (w.d == 6) k.down_k6_v2 else k.down_v2, s, .{ l.dims / 256, items, 1 }, 512, smemBytesV2(w.d, true), dn2);
        } else for (k.down_m_v2, mixed_widths) |f, k2| {
            if (l.mixed_d & @as(u32, 1) << k2 != 0) try goShared(f, s, .{ l.dims / 256, items, 1 }, 512, smemBytesV2(k2, true), dn2 ++ .{l.down_k2});
        }
        if (k.stats) recordStats(s, p, l, rows, tile_v2, skip, true, "v2", false);
    }
};

test "per-projection widths: the group fields, else uniform_k2, and a disagreement unverified" {
    var l: ex.Layer = .{ .gate = 0, .up = 0, .down = 0, .gate_k2 = 0, .up_k2 = 0, .down_k2 = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .experts = 9, .dims = 512, .width = 256, .codebook = .mcg, .uniform_k2 = 8 };
    try std.testing.expectEqual(@as(u32, 8), widths(l).gu);
    try std.testing.expectEqual(@as(u32, 8), widths(l).d);
    l.uniform_k2 = 0;
    l.uniform_k2_gu = 6;
    l.uniform_k2_d = 8;
    try std.testing.expectEqual(@as(u32, 6), widths(l).gu);
    try std.testing.expectEqual(@as(u32, 8), widths(l).d);
    try std.testing.expect(eligible(l));
    l.uniform_k2_d = 0;
    try std.testing.expectEqual(@as(u32, 0), widths(l).d);
    try std.testing.expect(!eligible(l));
    l.uniform_k2 = 8;
    l.uniform_k2_d = 0;
    try std.testing.expectEqual(@as(u32, 0), widths(l).gu); // gate/up 6 against every projection 8: unverified
    try std.testing.expect(!eligible(l));
    l.uniform_k2_gu = 8;
    try std.testing.expect(eligible(l));
}

test "mixed widths: 2, 3 and 4 bits an expert take a launch a width; a 5-bit expert or no mask does not" {
    var l: ex.Layer = .{ .gate = 0, .up = 0, .down = 0, .gate_k2 = 0, .up_k2 = 0, .down_k2 = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .experts = 9, .dims = 512, .width = 256, .codebook = .mcg };
    try std.testing.expect(!eligible(l));
    l.mixed_gu = 1 << 4 | 1 << 6;
    l.mixed_d = 1 << 4 | 1 << 6 | 1 << 8;
    try std.testing.expect(eligible(l));
    l.mixed_d |= 1 << 10;
    try std.testing.expect(!eligible(l));
    l.mixed_d = 0;
    l.uniform_k2_d = 6;
    try std.testing.expect(eligible(l)); // mixed gate and up, one verified down width
}

test "exl3p_v2 dynamic shared memory fits SM86/89/120/121 99 KiB ceiling for every width and rotation mode" {
    try std.testing.expectEqual(@as(u32, 49152), smemBytesV2(8, true));
    try std.testing.expectEqual(@as(u32, 81920), smemBytesV2(8, false));
    try std.testing.expectEqual(@as(u32, 45056), smemBytesV2(6, true));
    try std.testing.expectEqual(@as(u32, 77824), smemBytesV2(6, false));
    try std.testing.expectEqual(@as(u32, 40960), smemBytesV2(4, true));
    try std.testing.expectEqual(@as(u32, 73728), smemBytesV2(4, false));
    // Static rows_sh[128] = 512 bytes; total must stay under 99 KiB (101376 B).
    for ([_]u32{ 4, 6, 8 }) |k2| {
        try std.testing.expect(smemBytesV2(k2, true) + 512 <= 101376);
        try std.testing.expect(smemBytesV2(k2, false) + 512 <= 101376);
    }
}

test "exl3p_w80 dynamic shared memory stays at or below baseline and fits 2 CTA/SM (<= 50 KiB total/CTA)" {
    // Baseline tsmem_bytes<K2>(): 43008 (k2=8), 39936 (k2=6), 36864 (k2=4).
    const base = [_]u32{ 36864, 39936, 43008 };
    for ([_]u32{ 4, 6, 8 }, base) |k2, b| {
        const gu_shx = smemBytesW80(k2, true, false);
        const gu_nsh = smemBytesW80(k2, false, false);
        const dn = smemBytesW80(k2, true, true);
        try std.testing.expect(gu_shx <= b);
        try std.testing.expect(gu_nsh <= b);
        try std.testing.expect(dn <= b);
        // Static rows_sh[80] = 320 bytes; 1 KiB rounded total must stay <= 50 KiB (51200 B) for 2 CTA/SM on GB10.
        for ([_]u32{ gu_shx, gu_nsh, dn }) |dyn| {
            const aligned_total = std.mem.alignForward(u32, dyn + 320, 1024);
            try std.testing.expect(aligned_total * 2 <= 102400);
        }
    }
    try std.testing.expectEqual(@as(u32, 36864), smemBytesW80(8, true, false));
    try std.testing.expectEqual(@as(u32, 43008), smemBytesW80(8, false, false));
    try std.testing.expectEqual(@as(u32, 36864), smemBytesW80(8, true, true));
    try std.testing.expectEqual(@as(u32, 33792), smemBytesW80(6, true, false));
    try std.testing.expectEqual(@as(u32, 39936), smemBytesW80(6, false, false));
    try std.testing.expectEqual(@as(u32, 33280), smemBytesW80(6, true, true));
}

test "exl3p_w128 dynamic shared memory fits 2 CTA/SM (<= 50 KiB total/CTA) at every width and estItemWeightBytes matches GLM TP2" {
    try std.testing.expectEqual(@as(u32, 36864), smemBytesW128(4));
    try std.testing.expectEqual(@as(u32, 38912), smemBytesW128(6));
    try std.testing.expectEqual(@as(u32, 40960), smemBytesW128(8));
    // Static rows_sh[128] = 512 bytes; 1 KiB rounded total must stay <= 50 KiB (51200 B) for 2 CTA/SM on GB10.
    for ([_]u32{ 4, 6, 8 }) |k2| {
        const aligned_total = std.mem.alignForward(u32, smemBytesW128(k2) + 512, 1024);
        try std.testing.expect(aligned_total * 2 <= 102400);
    }
    const l: ex.Layer = .{ .gate = 0, .up = 0, .down = 0, .gate_k2 = 0, .up_k2 = 0, .down_k2 = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .experts = 288, .dims = 4096, .width = 1024, .codebook = .mcg, .uniform_k2 = 8 };
    try std.testing.expectEqual(@as(u64, 3 * 4096 * 1024 / 2), estItemWeightBytes(l));
}
