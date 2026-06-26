const std = @import("std");

export fn fib(n: i32) i32 {
    if ((n <= 1)) {
        return n;
    }
    var a: i32 = 0;
    var b: i32 = 1;
    var i: i32 = 2;
    while (i < (n + 1)) : (i += 1) {
        const temp: i32 = (a + b);
        a = b;
        b = temp;
    }
    return b;
}

export fn sum_squares(n: i32) i32 {
    var total: i32 = 0;
    var i: i32 = 0;
    while (i < n) : (i += 1) {
        total += (i * i);
    }
    return total;
}

export fn dot_product(n: i32) f32 {
    var sum: f32 = 0.0;
    var i: i32 = 0;
    while (i < n) : (i += 1) {
        const x: f32 = (0.001 * @as(f32, @floatFromInt(i)));
        const y: f32 = (0.002 * @as(f32, @floatFromInt(i)));
        sum += (x * y);
    }
    return sum;
}

pub fn main() !void {
    const result = fib(40);
    std.debug.print("{d}\n", .{result});
    const total = sum_squares(1000);
    std.debug.print("{d}\n", .{total});
    const dp = dot_product(100000);
    std.debug.print("{d}\n", .{dp});
}
