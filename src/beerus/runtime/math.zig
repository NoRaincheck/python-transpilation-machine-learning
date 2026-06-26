const std = @import("std");

pub fn sqrt(x: f32) f32 {
    return @sqrt(x);
}

pub fn absI32(x: i32) i32 {
    return if (x >= 0) x else -x;
}

pub fn sin(x: f32) f32 {
    return @sin(x);
}

pub fn cos(x: f32) f32 {
    return @cos(x);
}

pub fn tan(x: f32) f32 {
    return @tan(x);
}

pub fn exp(x: f32) f32 {
    return @exp(x);
}

pub fn log(x: f32) f32 {
    return @log(x);
}

pub fn log2(x: f32) f32 {
    return @log2(x);
}

pub fn log10(x: f32) f32 {
    return @log10(x);
}

pub fn pow(base: f32, exp_: f32) f32 {
    return std.math.pow(f32, base, exp_);
}

pub fn floor(x: f32) f32 {
    return @floor(x);
}

pub fn ceil(x: f32) f32 {
    return @ceil(x);
}
