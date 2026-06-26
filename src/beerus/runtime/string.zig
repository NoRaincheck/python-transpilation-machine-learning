const std = @import("std");

pub fn strConcat(a: []const u8, b: []const u8, allocator: std.mem.Allocator) ![]u8 {
    return std.mem.concat(allocator, u8, &.{ a, b });
}

pub fn strLen(s: []const u8) i32 {
    return @intCast(s.len);
}

pub fn strEq(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}
