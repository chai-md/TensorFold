const std = @import("std");
const cuda = @import("cuda");
const mm = @import("mm");
const kernels: mm.Kernels = .{
    .by_rows = .{ .{ .id = 16 }, .{ .id = 32 }, .{ .id = 64 }, .{ .id = 128 } },
    .packed_rows = @splat(.{ .{ .id = 16 }, .{ .id = 32 }, .{ .id = 64 }, .{ .id = 128 } }),
    .packed_prompt = .{ .{ .id = 204 }, .{ .id = 206 }, .{ .id = 208 } },
    .packed_prompt_v2 = .{ .{ .id = 304 }, .{ .id = 306 }, .{ .id = 308 } },
    .packed_prompt_64x128 = .{ .{ .id = 404 }, .{ .id = 406 }, .{ .id = 408 } },
    .prompt = .{ .id = 512 },
    .reduce = .{ .id = 1024 },
    .tile = .{},
    .tile_packed = @splat(.{}),
    .pdl = false,
};
test "verify and draft windows keep shape-selected split K at every width" {
    for ([_]u8{ 16, 4, 6, 8 }) |bits| for ([_]usize{ 1, 2, 3, 4, 8, 16, 17, 31, 32 }) |rows| {
        cuda.count = 0;
        try mm.matmul(&kernels, .{}, 4096, 2048, .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = bits }, 16384, 32768, rows, false, false);
        try std.testing.expectEqual(@as(usize, 2), cuda.count);
        try std.testing.expectEqual(@as(u32, 4), cuda.configs[0].grid.z);
        try std.testing.expectEqual(@as(u32, 1024), cuda.symbols[1]);
    };
}
test "prompt flag chooses one K slice even for one row, alone or many" {
    for ([_]u8{ 16, 4, 6, 8 }) |bits| for ([_]usize{ 1, 3, 16, 64, 127, 128, 129, 2048 }) |rows| {
        cuda.count = 0;
        try mm.matmul(&kernels, .{}, 4096, 2048, .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = bits }, 16384, 32768, rows, false, true);
        try std.testing.expectEqual(@as(usize, 1), cuda.count);
        try std.testing.expectEqual(@as(u32, 1), cuda.configs[0].grid.z);
        try std.testing.expectEqual(@as(u32, 256), cuda.configs[0].block.x);
    };
}

test "fixed K prompt experiment uses the same shape split across bucket, offset and tail boundaries" {
    var k = kernels;
    k.prompt_fixed_k = true;
    for ([_]u8{ 16, 4, 6, 8 }) |bits| for ([_]usize{ 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 2048 }) |rows| {
        cuda.count = 0;
        try mm.matmul(&k, .{}, 4096 + 7 * 2048 * 2, 2048, .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = bits }, 16384, 32768, rows, false, true);
        try std.testing.expectEqual(@as(usize, 2 * ((rows + 63) / 64)), cuda.count);
        var i: usize = 0;
        while (i < cuda.count) : (i += 2) {
            try std.testing.expectEqual(@as(u32, 4), cuda.configs[i].grid.z);
            try std.testing.expectEqual(@as(u32, 1024), cuda.symbols[i + 1]);
        }
    };
    try std.testing.expect(!kernels.prompt_fixed_k);
}

test "packed prompt 2-stage gate defaults off and selects packed_prompt with 2-stage shared bytes when on" {
    try std.testing.expect(!kernels.packed_prompt_s2);
    for ([_]u8{ 4, 6, 8 }, [_]u32{ 204, 206, 208 }) |bits, expected_s2| {
        cuda.count = 0;
        try mm.matmul(&kernels, .{}, 4096, 2048, .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = bits }, 16384, 32768, 256, false, true);
        try std.testing.expectEqual(@as(usize, 1), cuda.count);
        try std.testing.expectEqual(@as(u32, 128), cuda.symbols[0]);
        try std.testing.expectEqual(mm.sharedBytes(bits, 128), cuda.configs[0].shared);

        var k = kernels;
        k.packed_prompt_s2 = true;
        cuda.count = 0;
        try mm.matmul(&k, .{}, 4096, 2048, .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = bits }, 16384, 32768, 256, false, true);
        try std.testing.expectEqual(@as(usize, 1), cuda.count);
        try std.testing.expectEqual(expected_s2, cuda.symbols[0]);
        try std.testing.expectEqual(mm.sharedBytesStages(bits, 128, 2), cuda.configs[0].shared);

        // Decode windows keep packed_rows and 3-stage shared bytes even when packed_prompt_s2 is on.
        cuda.count = 0;
        try mm.matmul(&k, .{}, 4096, 2048, .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = bits }, 16384, 32768, 16, false, false);
        try std.testing.expectEqual(@as(usize, 2), cuda.count);
        try std.testing.expectEqual(@as(u32, 16), cuda.symbols[0]);
        try std.testing.expectEqual(mm.sharedBytes(bits, 16), cuda.configs[0].shared);
    }
    var k = kernels;
    k.packed_prompt_s2 = true;
    cuda.count = 0;
    try mm.matmul(&k, .{}, 4096, 2048, .{ .w = 8192, .s = 0, .n = 4096, .k = 2048, .bits = 16 }, 16384, 32768, 256, false, true);
    try std.testing.expectEqual(@as(usize, 1), cuda.count);
    try std.testing.expectEqual(@as(u32, 512), cuda.symbols[0]);
}

test "packed prompt 64x128s3 gate swaps ROWS_FIRST grid (row_blocks_64, cols_128), keeps SK=1 and 3-stage SMEM <= 50 KiB" {
    try std.testing.expect(!kernels.packed_prompt_wide);
    for ([_]u8{ 4, 6, 8 }, [_]u32{ 404, 406, 408 }, [_]u32{ 37632, 43776, 49920 }) |bits, expected, expected_smem| {
        try std.testing.expectEqual(expected_smem, mm.sharedBytes64x128(bits, 3));
        try std.testing.expect(std.mem.alignForward(u32, expected_smem, 1024) * 2 <= 102400);

        var k = kernels;
        k.packed_prompt_s2 = true;
        k.packed_prompt_s2_v2 = true;
        k.packed_prompt_wide = true;
        // M = 768 (12 blocks of 64), N = 4096 (32 tiles of 128), K = 4096 -> ROWS_FIRST grid = (12, 32, 1)
        cuda.count = 0;
        try mm.matmul(&k, .{}, 4096, 4096, .{ .w = 8192, .s = 12288, .n = 4096, .k = 4096, .bits = bits }, 16384, 32768, 768, true, true);
        try std.testing.expectEqual(@as(usize, 1), cuda.count);
        try std.testing.expectEqual(expected, cuda.symbols[0]);
        try std.testing.expectEqual(@as(u32, 12), cuda.configs[0].grid.x);
        try std.testing.expectEqual(@as(u32, 32), cuda.configs[0].grid.y);
        try std.testing.expectEqual(@as(u32, 1), cuda.configs[0].grid.z);
        try std.testing.expectEqual(@as(u32, 256), cuda.configs[0].block.x);
        try std.testing.expectEqual(expected_smem, cuda.configs[0].shared);

        // Odd tail M = 554 (ceil(554/64) = 9), N = 12584 (ceil(12584/128) = 99) -> grid = (9, 99, 1)
        cuda.count = 0;
        try mm.matmul(&k, .{}, 4096, 4096, .{ .w = 8192, .s = 12288, .n = 12584, .k = 4096, .bits = bits }, 16384, 32768, 554, false, true);
        try std.testing.expectEqual(@as(usize, 1), cuda.count);
        try std.testing.expectEqual(expected, cuda.symbols[0]);
        try std.testing.expectEqual(@as(u32, 9), cuda.configs[0].grid.x);
        try std.testing.expectEqual(@as(u32, 99), cuda.configs[0].grid.y);
        try std.testing.expectEqual(@as(u32, 1), cuda.configs[0].grid.z);

        // Decode windows keep packed_rows and split-K even when packed_prompt_wide is on.
        cuda.count = 0;
        try mm.matmul(&k, .{}, 4096, 2048, .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = bits }, 16384, 32768, 16, false, false);
        try std.testing.expectEqual(@as(usize, 2), cuda.count);
        try std.testing.expectEqual(@as(u32, 16), cuda.symbols[0]);
        try std.testing.expectEqual(@as(u32, 4), cuda.configs[0].grid.z);
    }
    // BF16 (bits=16) stays on k.prompt (512).
    var k = kernels;
    k.packed_prompt_wide = true;
    cuda.count = 0;
    try mm.matmul(&k, .{}, 4096, 2048, .{ .w = 8192, .s = 0, .n = 4096, .k = 2048, .bits = 16 }, 16384, 32768, 768, true, true);
    try std.testing.expectEqual(@as(usize, 1), cuda.count);
    try std.testing.expectEqual(@as(u32, 512), cuda.symbols[0]);
}
