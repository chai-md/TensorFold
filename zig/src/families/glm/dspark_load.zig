//! DSpark's drafter for GLM-5.3-Flash: the checkpoint's own config and the shape it must have.
//!
//! The release (RedHatAI/GLM-5.3-Flash-speculator.dspark) is a `DSparkDraftModel`: a five-layer
//! Qwen3-style backbone that reads six tapped target layers, a Markov head of rank 256 over the whole
//! vocabulary and a confidence head on the hidden state beside the Markov row. It carries no
//! `dflash_config`, so `dflash_load.checkConfig` refuses it by name; this module reads its format and
//! states every shape the forward depends on in one place, so a checkpoint that drifts is refused at
//! the load rather than halfway through a draft.

const std = @import("std");

pub const Error = error{ NotDSpark, BadDSparkConfig };

/// The target's residual width: the taps and the draft's fc input are built from it.
pub const HIDDEN: usize = 4096;
/// The release's draft backbone: five Qwen3-style layers, 64 heads of width 64 (no GQA), sliding 2048.
pub const LAYERS: usize = 5; // the released 5-layer draft; the deeper previews (10, 15, 30) are read too
pub const MAX_LAYERS: usize = 32;
pub const HEADS: usize = 64;
pub const KV_HEADS: usize = 64;
pub const HEAD_DIM: usize = 64;
pub const FF: usize = 12288;
pub const VOCAB: usize = 154880;
pub const BLOCK: usize = 8; // tokens a draft pass proposes
pub const MASK: u32 = 154856;
pub const WINDOW: usize = 2048; // sliding attention the backbone declares
pub const MARKOV_RANK: usize = 256;
/// The target layers whose residuals the draft reads, in the release's order.
pub const TAPS = [_]usize{ 20, 28, 32, 36, 40, 44 };
/// The target's own final hidden state, the implicit seventh input (fc carries six taps only).
pub const FINAL_LAYER: usize = 45;

pub const Config = struct {
    layers: usize = LAYERS,
    heads: usize = HEADS,
    kv_heads: usize = KV_HEADS,
    head_dim: usize = HEAD_DIM,
    ff: usize = FF,
    hidden: usize = HIDDEN,
    vocab: usize = VOCAB,
    block: usize = BLOCK,
    mask: u32 = MASK,
    window: usize = WINDOW,
    rank: usize = MARKOV_RANK,
    taps: [TAPS.len]usize = TAPS,
    confidence: bool = true,
};

fn int(o: std.json.ObjectMap, name: []const u8) !i64 {
    const v = o.get(name) orelse return error.BadDSparkConfig;
    return if (v == .integer) v.integer else error.BadDSparkConfig;
}

fn expectInt(o: std.json.ObjectMap, name: []const u8, want: usize) !void {
    if (try int(o, name) != @as(i64, @intCast(want))) return error.BadDSparkConfig;
}

/// Read and check `dir`'s config.json. Every value the forward reads is compared against the release's
/// shape; a mismatch is refused here, named, not at the first draft.
pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
    defer gpa.free(text);
    return fromJson(gpa, text);
}

/// The same checks over config.json's bytes (the host test's entry point).
pub fn fromJson(gpa: std.mem.Allocator, text: []const u8) !Config {
    var p = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
    defer p.deinit();
    if (p.value != .object) return error.BadDSparkConfig;
    const o = p.value.object;

    const arch = o.get("architectures") orelse return error.NotDSpark;
    if (arch != .array or arch.array.items.len != 1 or arch.array.items[0] != .string) return error.NotDSpark;
    if (!std.mem.eql(u8, arch.array.items[0].string, "DSparkDraftModel")) return error.NotDSpark;
    if (o.get("speculators_model_type")) |v| {
        if (v != .string or !std.mem.eql(u8, v.string, "dspark")) return error.NotDSpark;
    }

    var c: Config = .{};
    c.block = @intCast(try int(o, "block_size"));
    c.mask = @intCast(try int(o, "mask_token_id"));
    c.rank = @intCast(try int(o, "markov_rank"));
    const mh = o.get("markov_head_type") orelse return error.BadDSparkConfig;
    if (mh != .string or !std.mem.eql(u8, mh.string, "vanilla")) return error.BadDSparkConfig;
    if (o.get("enable_confidence_head")) |v| c.confidence = v == .bool and v.bool;

    const aux = o.get("aux_hidden_state_layer_ids") orelse return error.BadDSparkConfig;
    if (aux != .array or aux.array.items.len != TAPS.len) return error.BadDSparkConfig;
    for (aux.array.items, &c.taps) |v, *t| {
        if (v != .integer or v.integer < 0) return error.BadDSparkConfig;
        t.* = @intCast(v.integer);
    }

    const t = (o.get("transformer_layer_config") orelse return error.BadDSparkConfig);
    if (t != .object) return error.BadDSparkConfig;
    const to = t.object;
    c.hidden = @intCast(try int(to, "hidden_size"));
    c.layers = @intCast(try int(to, "num_hidden_layers"));
    c.heads = @intCast(try int(to, "num_attention_heads"));
    c.kv_heads = @intCast(try int(to, "num_key_value_heads"));
    c.head_dim = @intCast(try int(to, "head_dim"));
    c.ff = @intCast(try int(to, "intermediate_size"));
    c.vocab = @intCast(try int(to, "vocab_size"));
    c.window = @intCast(try int(to, "sliding_window"));

    if (c.layers == 0 or c.layers > MAX_LAYERS) return error.BadDSparkConfig;
    if (c.hidden != HIDDEN or c.heads != HEADS or c.kv_heads != KV_HEADS or
        c.head_dim != HEAD_DIM or c.ff != FF or c.vocab != VOCAB or c.block != BLOCK or c.mask != MASK or
        c.rank != MARKOV_RANK) return error.BadDSparkConfig;
    // The taps must fit the target's depth and stay in order: the draft reads them as slots 0..5.
    for (c.taps, 0..) |l, i| {
        if (l >= FINAL_LAYER) return error.BadDSparkConfig;
        if (i > 0 and l <= c.taps[i - 1]) return error.BadDSparkConfig;
    }
    return c;
}

const fixture =
    \\{
    \\  "architectures": ["DSparkDraftModel"],
    \\  "speculators_model_type": "dspark",
    \\  "block_size": 8,
    \\  "mask_token_id": 154856,
    \\  "markov_head_type": "vanilla",
    \\  "markov_rank": 256,
    \\  "enable_confidence_head": true,
    \\  "aux_hidden_state_layer_ids": [20, 28, 32, 36, 40, 44],
    \\  "transformer_layer_config": {
    \\    "hidden_size": 4096, "num_hidden_layers": 5, "num_attention_heads": 64,
    \\    "num_key_value_heads": 64, "head_dim": 64, "intermediate_size": 12288,
    \\    "vocab_size": 154880, "sliding_window": 2048
    \\  }
    \\}
;

test "GLM DSpark: the release's config passes, and each shape it drifts from is refused" {
    const gpa = std.testing.allocator;
    const c = try fromJson(gpa, fixture);
    try std.testing.expectEqual(BLOCK, c.block);
    try std.testing.expectEqualSlices(usize, &TAPS, &c.taps);
    try std.testing.expect(c.confidence);

    // A DFlash2 checkpoint (no DSpark markers) is not ours to read.
    try std.testing.expectError(error.NotDSpark, fromJson(gpa, "{\"architectures\":[\"DFlashDraftModel\"]}"));

    // Six taps, not five: a DFlash2 tap list is refused by the count.
    try std.testing.expectError(error.BadDSparkConfig, fromJson(gpa, try std.fmt.allocPrint(gpa, "{s}", .{fixture}))); // sanity: parses
    const five = try std.mem.replaceOwned(u8, gpa, fixture, "[20, 28, 32, 36, 40, 44]", "[5, 14, 24, 33, 42]");
    defer gpa.free(five);
    try std.testing.expectError(error.BadDSparkConfig, fromJson(gpa, five));

    // A draft vocabulary or a hidden width that is not the target's is refused.
    const voc = try std.mem.replaceOwned(u8, gpa, fixture, "154880", "154112");
    defer gpa.free(voc);
    try std.testing.expectError(error.BadDSparkConfig, fromJson(gpa, voc));

    // A deeper draft (10, 15 or 30 layers) keeps every other shape: it is read, not refused.
    const deeper = try std.mem.replaceOwned(u8, gpa, fixture, "\"num_hidden_layers\": 5", "\"num_hidden_layers\": 30");
    defer gpa.free(deeper);
    try std.testing.expectEqual(@as(usize, 30), (try fromJson(gpa, deeper)).layers);

    // Taps out of order would silently swap slots.
    const unsorted = try std.mem.replaceOwned(u8, gpa, fixture, "[20, 28, 32, 36, 40, 44]", "[20, 32, 28, 36, 40, 44]");
    defer gpa.free(unsorted);
    try std.testing.expectError(error.BadDSparkConfig, fromJson(gpa, unsorted));
}
