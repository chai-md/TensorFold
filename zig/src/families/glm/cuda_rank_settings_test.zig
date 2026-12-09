//! CUDA GLM startup switches and rank agreement.
const std = @import("std");
const ranks = @import("cuda_ranks.zig");
const Settings = ranks.Settings;
const Fingerprint = ranks.Fingerprint;
const Mismatch = ranks.Mismatch;
const mismatch = ranks.mismatch;
const wirePieces = ranks.wirePieces;
const toolPieces = ranks.toolPieces;

test "TF_GLM_PAIR_EXPERTS: off by default, 0 or 1, and every rank must agree" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_PAIR_EXPERTS")) "1" else null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_PAIR_EXPERTS")) "0" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_PAIR_EXPERTS")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect(!(try Settings.read(Reader.absent, &problem)).pair_experts);
    const on = try Settings.read(Reader.on, &problem);
    try std.testing.expect(on.pair_experts);
    try std.testing.expect(!(try Settings.read(Reader.off, &problem)).pair_experts);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_PAIR_EXPERTS: 0 or 1", problem);
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, .{}, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .pair_experts, .rank = 1 }, mismatch(&all).?);
}

test "TF_GLM_PAIR_DRAFTER: off by default, 0 or 1, and every rank must agree" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_PAIR_DRAFTER")) "1" else null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_PAIR_DRAFTER")) "0" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_PAIR_DRAFTER")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect(!(try Settings.read(Reader.absent, &problem)).pair_drafter);
    const on = try Settings.read(Reader.on, &problem);
    try std.testing.expect(on.pair_drafter);
    try std.testing.expect(!(try Settings.read(Reader.off, &problem)).pair_drafter);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_PAIR_DRAFTER: 0 or 1", problem);
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, .{}, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .pair_drafter, .rank = 1 }, mismatch(&all).?);
}

test "TF_GLM_EXL3P: off by default, 0 or 1, and every rank must agree" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_EXL3P")) "1" else null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_EXL3P")) "0" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_EXL3P")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect(!(try Settings.read(Reader.absent, &problem)).exl3p);
    const on = try Settings.read(Reader.on, &problem);
    try std.testing.expect(on.exl3p);
    try std.testing.expect(!(try Settings.read(Reader.off, &problem)).exl3p);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_EXL3P: 0 or 1", problem);
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, .{}, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .exl3p, .rank = 1 }, mismatch(&all).?);
}

test "TF_GLM_MM_S2: off by default, 0 or 1, and every rank must agree" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_MM_S2")) "1" else null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_MM_S2")) "0" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_MM_S2")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect(!(try Settings.read(Reader.absent, &problem)).mm_s2);
    const on = try Settings.read(Reader.on, &problem);
    try std.testing.expect(on.mm_s2);
    try std.testing.expect(!(try Settings.read(Reader.off, &problem)).mm_s2);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_MM_S2: 0 or 1", problem);
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, .{}, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .mm_s2, .rank = 1 }, mismatch(&all).?);
}

test "TF_GLM_EXL3P_V2: off by default, 0 or 1, and every rank must agree" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_EXL3P_V2")) "1" else null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_EXL3P_V2")) "0" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_EXL3P_V2")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect(!(try Settings.read(Reader.absent, &problem)).exl3p_v2);
    const on = try Settings.read(Reader.on, &problem);
    try std.testing.expect(on.exl3p_v2);
    try std.testing.expect(!(try Settings.read(Reader.off, &problem)).exl3p_v2);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_EXL3P_V2: 0 or 1", problem);
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, .{}, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .exl3p_v2, .rank = 1 }, mismatch(&all).?);
}

test "TF_GLM_MM_S2_V2: off by default, 0 or 1, and every rank must agree" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_MM_S2_V2")) "1" else null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_MM_S2_V2")) "0" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_MM_S2_V2")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect(!(try Settings.read(Reader.absent, &problem)).mm_s2_v2);
    const on = try Settings.read(Reader.on, &problem);
    try std.testing.expect(on.mm_s2_v2);
    try std.testing.expect(!(try Settings.read(Reader.off, &problem)).mm_s2_v2);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_MM_S2_V2: 0 or 1", problem);
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, .{}, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .mm_s2_v2, .rank = 1 }, mismatch(&all).?);
}

test "TF_GLM_EXL3P_W80: off by default, 0 or 1, and every rank must agree" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_EXL3P_W80")) "1" else null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_EXL3P_W80")) "0" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_EXL3P_W80")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect(!(try Settings.read(Reader.absent, &problem)).exl3p_w80);
    const on = try Settings.read(Reader.on, &problem);
    try std.testing.expect(on.exl3p_w80);
    try std.testing.expect(!(try Settings.read(Reader.off, &problem)).exl3p_w80);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_EXL3P_W80: 0 or 1", problem);
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, .{}, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .exl3p_w80, .rank = 1 }, mismatch(&all).?);
}

test "TF_GLM_EXL3P_W128: off by default, 0 or 1, and every rank must agree" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_EXL3P_W128")) "1" else null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_EXL3P_W128")) "0" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_EXL3P_W128")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect(!(try Settings.read(Reader.absent, &problem)).exl3p_w128);
    const on = try Settings.read(Reader.on, &problem);
    try std.testing.expect(on.exl3p_w128);
    try std.testing.expect(!(try Settings.read(Reader.off, &problem)).exl3p_w128);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_EXL3P_W128: 0 or 1", problem);
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, .{}, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .exl3p_w128, .rank = 1 }, mismatch(&all).?);
}

test "TF_GLM_EXL3P_FUSED_ROT: off by default, requires TF_GLM_EXL3P_W128=1, and every rank must agree" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn alone(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_EXL3P_FUSED_ROT")) "1" else null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            if (std.mem.eql(u8, key, "TF_GLM_EXL3P_W128")) return "1";
            if (std.mem.eql(u8, key, "TF_GLM_EXL3P_FUSED_ROT")) return "1";
            return null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_EXL3P_FUSED_ROT")) "0" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_EXL3P_FUSED_ROT")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect(!(try Settings.read(Reader.absent, &problem)).exl3p_fused_rot);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.alone, &problem));
    try std.testing.expectEqualStrings("TF_GLM_EXL3P_FUSED_ROT=1 requires TF_GLM_EXL3P_W128=1", problem);
    const on = try Settings.read(Reader.on, &problem);
    try std.testing.expect(on.exl3p_w128 and on.exl3p_fused_rot);
    try std.testing.expect(!(try Settings.read(Reader.off, &problem)).exl3p_fused_rot);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_EXL3P_FUSED_ROT: 0 or 1", problem);
    var other = on;
    other.exl3p_fused_rot = false;
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, other, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .exl3p_fused_rot, .rank = 1 }, mismatch(&all).?);
}

test "TF_GLM_MM_64X128: off by default, 0 or 1, and every rank must agree" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_MM_64X128")) "1" else null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_MM_64X128")) "0" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_MM_64X128")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect(!(try Settings.read(Reader.absent, &problem)).mm_64x128);
    const on = try Settings.read(Reader.on, &problem);
    try std.testing.expect(on.mm_64x128);
    try std.testing.expect(!(try Settings.read(Reader.off, &problem)).mm_64x128);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_MM_64X128: 0 or 1", problem);
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, .{}, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .mm_64x128, .rank = 1 }, mismatch(&all).?);
}

test "TF_GLM_ABSORB_MMA: off by default, 0 or 1, and every rank must agree" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_ABSORB_MMA")) "1" else null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_ABSORB_MMA")) "0" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_ABSORB_MMA")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect(!(try Settings.read(Reader.absent, &problem)).absorb_mma);
    const on = try Settings.read(Reader.on, &problem);
    try std.testing.expect(on.absorb_mma);
    try std.testing.expect(!(try Settings.read(Reader.off, &problem)).absorb_mma);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_ABSORB_MMA: 0 or 1", problem);
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, .{}, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .absorb_mma, .rank = 1 }, mismatch(&all).?);
}

test "TF_GLM_MLA_FUSED: off by default, 0 or 1, and every rank must agree" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_MLA_FUSED")) "1" else null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_MLA_FUSED")) "0" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_MLA_FUSED")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect(!(try Settings.read(Reader.absent, &problem)).mla_fused);
    const on = try Settings.read(Reader.on, &problem);
    try std.testing.expect(on.mla_fused);
    try std.testing.expect(!(try Settings.read(Reader.off, &problem)).mla_fused);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_MLA_FUSED: 0 or 1", problem);
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, .{}, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .mla_fused, .rank = 1 }, mismatch(&all).?);
}

test "TF_GLM_MLA_DENSE_FUSED: off by default, requires TF_GLM_MLA_FUSED=1, 0 or 1, and every rank must agree" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            if (std.mem.eql(u8, key, "TF_GLM_MLA_FUSED")) return "1";
            return if (std.mem.eql(u8, key, "TF_GLM_MLA_DENSE_FUSED")) "1" else null;
        }
        fn alone(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_MLA_DENSE_FUSED")) "1" else null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_MLA_DENSE_FUSED")) "0" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_MLA_DENSE_FUSED")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect(!(try Settings.read(Reader.absent, &problem)).mla_dense_fused);
    const on = try Settings.read(Reader.on, &problem);
    try std.testing.expect(on.mla_fused and on.mla_dense_fused);
    try std.testing.expect(!(try Settings.read(Reader.off, &problem)).mla_dense_fused);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.alone, &problem));
    try std.testing.expectEqualStrings("TF_GLM_MLA_DENSE_FUSED=1 requires TF_GLM_MLA_FUSED=1", problem);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_MLA_DENSE_FUSED: 0 or 1", problem);
    const fused_only: Settings = .{ .mla_fused = true };
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, fused_only, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .mla_dense_fused, .rank = 1 }, mismatch(&all).?);
}

test "TF_GLM_BUF_ALIAS: off by default, 0 or 1, and every rank must agree" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_BUF_ALIAS")) "1" else null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_BUF_ALIAS")) "0" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_BUF_ALIAS")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect(!(try Settings.read(Reader.absent, &problem)).buf_alias);
    const on = try Settings.read(Reader.on, &problem);
    try std.testing.expect(on.buf_alias);
    try std.testing.expect(!(try Settings.read(Reader.off, &problem)).buf_alias);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_BUF_ALIAS: 0 or 1", problem);
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, .{}, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .buf_alias, .rank = 1 }, mismatch(&all).?);
}

test "TF_GLM_KDA_GRID: off by default, 0 or 1, and every rank must agree" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_KDA_GRID")) "1" else null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_KDA_GRID")) "0" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_KDA_GRID")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect(!(try Settings.read(Reader.absent, &problem)).kda_grid);
    const on = try Settings.read(Reader.on, &problem);
    try std.testing.expect(on.kda_grid);
    try std.testing.expect(!(try Settings.read(Reader.off, &problem)).kda_grid);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_KDA_GRID: 0 or 1", problem);
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, .{}, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .kda_grid, .rank = 1 }, mismatch(&all).?);
}

test "TF_GLM_EXL3_PROMPT_TAIL: off by default, 0 or 1, and every rank must agree" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_EXL3_PROMPT_TAIL")) "1" else null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_EXL3_PROMPT_TAIL")) "0" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_EXL3_PROMPT_TAIL")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect(!(try Settings.read(Reader.absent, &problem)).exl3_prompt_tail);
    const on = try Settings.read(Reader.on, &problem);
    try std.testing.expect(on.exl3_prompt_tail);
    try std.testing.expect(!(try Settings.read(Reader.off, &problem)).exl3_prompt_tail);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_EXL3_PROMPT_TAIL: 0 or 1", problem);
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, .{}, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .exl3_prompt_tail, .rank = 1 }, mismatch(&all).?);
}

test "GLM gather post: TF_GLM_PREFILL_ROCE off by default, 0 or 1, and every rank must agree" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_PREFILL_ROCE")) "1" else null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_PREFILL_ROCE")) "0" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_PREFILL_ROCE")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect(!(try Settings.read(Reader.absent, &problem)).prefill_roce);
    const on = try Settings.read(Reader.on, &problem);
    try std.testing.expect(on.prefill_roce);
    try std.testing.expect(!(try Settings.read(Reader.off, &problem)).prefill_roce);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_PREFILL_ROCE: 0 or 1", problem);
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, on, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, .{}, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .prefill_roce, .rank = 1 }, mismatch(&all).?);
}

test "wire pieces: a blank override is unset; the tools' form takes its world from TF_GLM_WORLD" {
    const Reader = struct {
        fn at(key: [:0]const u8, world: ?[]const u8, pieces: ?[]const u8) ?[]const u8 {
            if (std.mem.eql(u8, key, "TF_GLM_CHUNK_SOLO")) return "4096";
            if (std.mem.eql(u8, key, "TF_GLM_ROCE_MULTI")) return "1";
            if (std.mem.eql(u8, key, "TF_GLM_WORLD")) return world;
            if (std.mem.eql(u8, key, "TF_GLM_OVERLAP_PIECES")) return pieces;
            return null;
        }
        fn blank(key: [:0]const u8) ?[]const u8 {
            return at(key, null, " ");
        }
        fn three(key: [:0]const u8) ?[]const u8 {
            return at(key, "3", null);
        }
        fn none(key: [:0]const u8) ?[]const u8 {
            return at(key, null, null);
        }
    };
    var s: Settings = .{ .solo = true, .roce_multi = true, .pieces = 3 };
    wirePieces(&s, 3, Reader.blank);
    try std.testing.expectEqual(@as(u32, 8), s.pieces);
    s.pieces = 3;
    toolPieces(&s, Reader.three);
    try std.testing.expectEqual(@as(u32, 8), s.pieces);
    s.pieces = 3;
    toolPieces(&s, Reader.none);
    try std.testing.expectEqual(@as(u32, 3), s.pieces);
}

test "GLM gather post: strict default-on setting and every-rank agreement" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_GATHER_POST")) "0" else null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_GATHER_POST")) "1" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_GATHER_POST")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect((try Settings.read(Reader.absent, &problem)).gather_post);
    try std.testing.expect((try Settings.read(Reader.on, &problem)).gather_post);
    const off = try Settings.read(Reader.off, &problem);
    try std.testing.expect(!off.gather_post);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_GATHER_POST: 0 or 1", problem);
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, .{}, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, off, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .gather_post, .rank = 1 }, mismatch(&all).?);
}

test "GLM shared expert: strict default-on setting and every-rank agreement" {
    const Reader = struct {
        fn absent(_: [:0]const u8) ?[]const u8 {
            return null;
        }
        fn off(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_SHARED_EXPERT")) "0" else null;
        }
        fn on(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_SHARED_EXPERT")) "1" else null;
        }
        fn bad(key: [:0]const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, "TF_GLM_SHARED_EXPERT")) "2" else null;
        }
    };
    var problem: []const u8 = "";
    try std.testing.expect((try Settings.read(Reader.absent, &problem)).shared_expert);
    try std.testing.expect((try Settings.read(Reader.on, &problem)).shared_expert);
    const off = try Settings.read(Reader.off, &problem);
    try std.testing.expect(!off.shared_expert);
    try std.testing.expectError(error.BadSetting, Settings.read(Reader.bad, &problem));
    try std.testing.expectEqualStrings("TF_GLM_SHARED_EXPERT: 0 or 1", problem);
    const all = [_]Fingerprint{ Fingerprint.of(2, 0, .{}, 8192, true, @splat(0), @splat(0), @splat(0)), Fingerprint.of(2, 1, off, 8192, true, @splat(0), @splat(0), @splat(0)) };
    try std.testing.expectEqual(Mismatch{ .field = .shared_expert, .rank = 1 }, mismatch(&all).?);
}
