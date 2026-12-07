//! Either drafter the engine can run: DFlash2's (dflash.zig) or DSpark's (dspark.zig). The engine's
//! draft path calls the same seven methods on whichever is loaded; the checkpoint's config decides.
const std = @import("std");
const dflash = @import("dflash.zig");
const dspark = @import("dspark.zig");
const taps_mod = @import("cuda_taps.zig");
const dflash_draw = @import("dflash_draw.zig");

pub const Any = union(enum) {
    dflash: *dflash.Drafter,
    dspark: *dspark.Drafter,

    pub fn taps(dr: Any, chunk: bool) taps_mod.Taps {
        return switch (dr) {
            .dflash => |d| d.taps(chunk),
            .dspark => |d| dspark.tapsOf(d, chunk),
        };
    }

    /// The drafter's linear precision (0: bf16) and the checkpoint's identity, for the price cache.
    pub fn bitsOf(dr: Any) u8 {
        return switch (dr) {
            .dflash => |d| d.bits,
            .dspark => 0,
        };
    }

    pub fn digestOf(dr: Any) [32]u8 {
        return switch (dr) {
            .dflash => |d| d.checkpoint_digest,
            .dspark => @splat(0),
        };
    }

    /// The chain's cut knobs: DFlash2 reads them at load; DSpark drafts greedily and takes the defaults.
    pub fn knobsOf(dr: Any) dflash_draw.Knobs {
        return switch (dr) {
            .dflash => |d| d.knobs,
            .dspark => .{},
        };
    }

    /// The tap buffer the target forward writes into (a prompt chunk's or a verify's).
    pub fn tapBuf(dr: Any, chunk: bool) u64 {
        return switch (dr) {
            .dflash => |d| if (chunk) d.taps_prefill else d.taps_step,
            .dspark => |d| if (chunk) d.taps_ing else d.taps_step,
        };
    }

    pub fn restart(dr: Any, i: u32, from: usize) !void {
        switch (dr) {
            .dflash => |d| try d.restart(i, from),
            .dspark => |d| try dspark.restart(d, i, from),
        }
    }

    pub fn noteVerify(dr: Any, i: u32, row0: usize, rows: usize, pos0: usize, first: bool) !void {
        switch (dr) {
            .dflash => |d| try d.noteVerify(i, row0, rows, pos0, first),
            .dspark => |d| try dspark.noteVerify(d, i, row0, rows, pos0, first),
        }
    }

    pub fn prompt(dr: Any, e: anytype, i: u32, start: usize, rows: usize, len: usize) !void {
        switch (dr) {
            .dflash => |d| try d.prompt(e, i, start, rows, len),
            .dspark => |d| try dspark.prompt(d, e, i, start, rows, len),
        }
    }

    pub fn promptSegment(dr: Any, e: anytype, i: u32, start: usize, rows: usize, len: usize, row0: usize) !void {
        switch (dr) {
            .dflash => |d| try d.promptSegment(e, i, start, rows, len, row0),
            .dspark => |d| try dspark.promptSegment(d, e, i, start, rows, len, row0),
        }
    }

    pub fn draft(dr: Any, e: anytype, reqs: []const dflash.Req) !void {
        switch (dr) {
            .dflash => |d| try d.draft(e, reqs),
            .dspark => |d| {
                var conv: [dspark.MAX_S]dspark.Req = undefined;
                if (reqs.len > conv.len) return error.TooManyStreams;
                for (reqs, 0..) |q, j| conv[j] = .{ .slot = q.slot, .pos = q.pos, .n = q.n, .anchor = q.anchor, .propose = q.propose, .out = q.out };
                try dspark.draft(d, e, conv[0..reqs.len]);
            },
        }
    }

    pub fn deinit(dr: Any, gpa: std.mem.Allocator) void {
        switch (dr) {
            .dflash => |d| d.deinit(),
            .dspark => |d| d.deinit(gpa),
        }
    }
};
