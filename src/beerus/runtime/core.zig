const std = @import("std");
const Allocator = std.mem.Allocator;

pub fn NdArray(comptime T: type) type {
    return struct {
        data: []T,
        shape: []usize,
        strides: []usize,
        ndim: usize,
        allocator: Allocator,

        pub fn deinit(self: *NdArray(T)) void {
            self.allocator.free(self.data);
            self.allocator.free(self.shape);
            self.allocator.free(self.strides);
        }

        pub fn len(self: *const NdArray(T)) usize {
            return self.data.len;
        }
    };
}

pub fn computeStrides(allocator: Allocator, shape: []const usize) ![]usize {
    const ndim = shape.len;
    if (ndim == 0) return &[_]usize{};
    var strides = try allocator.alloc(usize, ndim);
    strides[ndim - 1] = 1;
    var i: usize = ndim - 1;
    while (i > 0) {
        i -= 1;
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    return strides;
}

pub fn rangeInt(allocator: Allocator, n: i32) ![]i32 {
    var result = try allocator.alloc(i32, @intCast(n));
    for (0..@intCast(n)) |i| {
        result[i] = @intCast(i);
    }
    return result;
}

pub fn rangeStartEnd(allocator: Allocator, start: i32, end: i32) ![]i32 {
    const len_ = @as(usize, @intCast(end - start));
    var result = try allocator.alloc(i32, len_);
    for (0..len_) |i| {
        result[i] = @intCast(@as(i64, @intCast(start)) + @as(i64, @intCast(i)));
    }
    return result;
}

pub fn maxF32(a: f32, b: f32) f32 {
    return if (a > b) a else b;
}

pub fn minF32(a: f32, b: f32) f32 {
    return if (a < b) a else b;
}

pub fn sumListF32(arr: []const f32) f32 {
    var total: f32 = 0;
    for (arr) |v| {
        total += v;
    }
    return total;
}

pub fn sumListI32(arr: []const i32) i32 {
    var total: i32 = 0;
    for (arr) |v| {
        total += v;
    }
    return total;
}

pub fn printNdArrayF32(a: NdArray(f32)) void {
    std.debug.print("[", .{});
    for (a.data, 0..) |val, i| {
        if (i > 0) std.debug.print(", ", .{});
        std.debug.print("{d}", .{val});
    }
    std.debug.print("]", .{});
}

pub fn printNdArrayI32(a: NdArray(i32)) void {
    std.debug.print("[", .{});
    for (a.data, 0..) |val, i| {
        if (i > 0) std.debug.print(", ", .{});
        std.debug.print("{d}", .{val});
    }
    std.debug.print("]", .{});
}
