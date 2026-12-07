//! DFlash2's taps on the target's forward: after each tapped layer, its rows' 4-stream mean into one tap slot.
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");

/// The target layers DFlash2 reads (incoai/GLM-5.3-Flash-DFlash2's target_layer_ids), in tap-slot order.
pub const layers = [_]usize{ 5, 14, 24, 33, 42 };

/// The target layers DSpark reads (RedHatAI/GLM-5.3-Flash-speculator.dspark's
/// aux_hidden_state_layer_ids), in tap-slot order. Six slots: df_tap6's row layout.
pub const dspark_layers = [_]usize{ 20, 28, 32, 36, 40, 44 };
/// The slots a DSpark tap row carries, and so its row stride (df_tap6's).
pub const dspark_slots: usize = dspark_layers.len;

/// df_tap's D: the hidden size of a residual stream and of a tap slot.
pub const hidden = 4096;

/// Layer `j`'s tap slot, or null when DFlash2 does not read layer `j`.
pub fn slot(j: usize) ?i32 {
    return slotIn(&layers, j);
}

/// Layer `j`'s slot in `table`, or null when that table does not read layer `j`.
pub fn slotIn(table: []const usize, j: usize) ?i32 {
    for (table, 0..) |l, i| if (l == j) return @intCast(i);
    return null;
}

/// Where a forward's taps go: rows [R][slots * hidden] bf16 at `out`, through `f` (glm_dflash's
/// df_tap, five slots, or df_tap6, six). The default is DFlash2's; a DSpark drafter passes its own.
pub const Taps = struct {
    f: cuda.Function,
    out: u64,
    /// The slots a row carries: the row stride is `slots * hidden`.
    slots: usize = layers.len,
    /// The target layers read, in slot order.
    table: []const usize = &layers,

    /// After layer `j` (nothing off the tapped layers): rows lo..lo + n of residual `x` (bf16 [rows][4][hidden]).
    pub fn at(t: Taps, s: cuda.Stream, j: usize, x: u64, lo: usize, n: usize) !void {
        const k = slotIn(t.table, j) orelse return;
        if (n == 0) return;
        var a: cuda.Args = .{};
        a.add(x + lo * 4 * hidden * 2);
        a.add(t.out + lo * t.slots * hidden * 2);
        a.add(k);
        a.add(@as(i32, 0)); // the mean of the 4 streams (df_tap's mode 0)
        try cuda_pdl.launch(t.f, .{ .grid = .{ .x = @intCast(n), .y = hidden / 1024 }, .block = .{ .x = 256 } }, s, &a);
    }
};
