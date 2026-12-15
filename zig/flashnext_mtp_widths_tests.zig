const std = @import("std");
const widths = @import("src/families/flashnext/mtp_widths.zig");
const shape = @import("flashnext_memory").shape;

test "mtp widths: the 125B shape gives the widths the head used as constants" {
    const w = try widths.Widths.of(shape.flashnext_125b);
    try std.testing.expectEqual(@as(usize, 2560), w.hidden);
    try std.testing.expectEqual(@as(usize, 10240), w.wide);
    try std.testing.expectEqual(@as(usize, 6144), w.attn);
    try std.testing.expectEqual(@as(usize, 13952), w.proj);
    try std.testing.expectEqual(@as(usize, 24), w.heads);
    try std.testing.expectEqual(@as(usize, 256), w.head_dim);
    try std.testing.expectEqual(@as(usize, 512), w.kv);
    try std.testing.expectEqual(@as(usize, 512), w.index);
}

test "mtp widths: the 35B shape gives its own widths" {
    const w = try widths.Widths.of(shape.qwen4_35b);
    try std.testing.expectEqual(@as(usize, 2048), w.hidden);
    try std.testing.expectEqual(@as(usize, 8192), w.wide);
    try std.testing.expectEqual(@as(usize, 4096), w.attn);
    try std.testing.expectEqual(@as(usize, 9856), w.proj);
    try std.testing.expectEqual(@as(usize, 16), w.heads);
}

test "mtp widths: they agree with the shape's own helpers" {
    for (shape.all) |s| {
        const w = try widths.Widths.of(s);
        try std.testing.expectEqual(s.wide(), w.wide);
        try std.testing.expectEqual(s.attnWidth(), w.attn);
        try std.testing.expectEqual(s.attnProjWidth(), w.proj);
        try std.testing.expectEqual(s.kvWidth(), w.kv);
    }
}

test "mtp widths: the pair copy's row sizes do not depend on the shape" {
    const a = try widths.Widths.of(shape.flashnext_125b);
    const b = try widths.Widths.of(shape.qwen4_35b);
    try std.testing.expectEqual(a.kv, b.kv);
    try std.testing.expectEqual(a.head_dim, b.head_dim);
    try std.testing.expectEqual(shape.flashnext_125b.index_dim, shape.qwen4_35b.index_dim);
}

test "mtp widths: a shape that overflows is refused, not wrapped" {
    var s = shape.qwen4_35b;
    s.hidden = std.math.maxInt(usize);
    try std.testing.expectError(error.Overflow, widths.Widths.of(s));
    s = shape.qwen4_35b;
    s.heads = std.math.maxInt(usize);
    try std.testing.expectError(error.Overflow, widths.Widths.of(s));
    try std.testing.expectError(error.Overflow, widths.span(&.{ std.math.maxInt(usize), 2 }));
    try std.testing.expectEqual(@as(usize, 24), try widths.span(&.{ 2, 3, 4 }));
}

const sources = [_]struct { name: []const u8, text: []const u8 }{
    .{ .name = "batch_draft.zig", .text = @embedFile("src/families/flashnext/batch_draft.zig") },
    .{ .name = "replay_mtp.zig", .text = @embedFile("src/families/flashnext/replay_mtp.zig") },
    .{ .name = "replay_prompt_chunks.zig", .text = @embedFile("src/families/flashnext/replay_prompt_chunks.zig") },
};

fn mtpOnly(name: []const u8, text: []const u8) []const u8 {
    if (!std.mem.eql(u8, name, "replay_prompt_chunks.zig")) return text;
    const at = std.mem.indexOf(u8, text, "pub fn mtpKeys").?;
    return text[at..];
}

test "mtp widths: the draft head's host code takes no 125B constant" {
    const banned = [_][]const u8{ "fz.WIDE", "fz.D;", ", D,", "* WIDE", "(WIDE", ", 6144,", "13952", "* 24 *" };
    for (sources) |src| {
        const text = mtpOnly(src.name, src.text);
        try std.testing.expect(std.mem.indexOf(u8, text, "mtp_widths.Widths.of") != null);
        for (banned) |b| {
            if (std.mem.indexOf(u8, text, b) != null) {
                std.debug.print("{s}: host constant '{s}'\n", .{ src.name, b });
                return error.HostConstant;
            }
        }
    }
}
