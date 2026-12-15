//! The draft head's widths and byte spans from the checkpoint shape, in checked arithmetic.
const std = @import("std");
const shape = @import("flashnext_memory").shape;

pub const Error = error{Overflow};

pub const Widths = struct {
    hidden: usize,
    wide: usize,
    attn: usize,
    proj: usize,
    heads: usize,
    head_dim: usize,
    kv: usize,
    index: usize,

    pub fn of(s: shape.Shape) Error!Widths {
        const attn = try std.math.mul(usize, s.heads, s.head_dim);
        const kv = try std.math.mul(usize, s.kv_heads, s.head_dim);
        const index_q = try std.math.mul(usize, s.index_heads, s.index_dim);
        const index = try std.math.mul(usize, try std.math.add(usize, s.index_heads, s.index_kv_heads), s.index_dim);
        const q = try std.math.mul(usize, 2, attn);
        const k = try std.math.mul(usize, 2, kv);
        return .{
            .hidden = s.hidden,
            .wide = try std.math.mul(usize, s.hidden, s.hc_count),
            .attn = attn,
            .proj = try std.math.add(usize, try std.math.add(usize, q, k), index),
            .heads = s.heads,
            .head_dim = s.head_dim,
            .kv = kv,
            .index = index_q,
        };
    }
};

/// The product of `factors`, such as a row index times a row's element count times the element size.
pub fn span(factors: []const usize) Error!usize {
    var n: usize = 1;
    for (factors) |f| n = try std.math.mul(usize, n, f);
    return n;
}
