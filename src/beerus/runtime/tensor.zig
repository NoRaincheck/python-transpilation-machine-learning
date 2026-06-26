const std = @import("std");
const Allocator = std.mem.Allocator;
const core = @import("core.zig");
const NdArray = core.NdArray;

pub fn arrayF32(allocator: Allocator, data: []const f32) !NdArray(f32) {
    const shape = try allocator.alloc(usize, 1);
    shape[0] = data.len;
    const strides = try core.computeStrides(allocator, shape);
    const data_copy = try allocator.dupe(f32, data);
    return NdArray(f32){
        .data = data_copy,
        .shape = shape,
        .strides = strides,
        .ndim = 1,
        .allocator = allocator,
    };
}

pub fn zerosF32(allocator: Allocator, shape: []const usize) !NdArray(f32) {
    var total: usize = 1;
    for (shape) |s| {
        total *= s;
    }
    const data = try allocator.alloc(f32, total);
    @memset(data, 0.0);
    const shape_copy = try allocator.dupe(usize, shape);
    const strides = try core.computeStrides(allocator, shape_copy);
    return NdArray(f32){
        .data = data,
        .shape = shape_copy,
        .strides = strides,
        .ndim = shape.len,
        .allocator = allocator,
    };
}

pub fn onesF32(allocator: Allocator, shape: []const usize) !NdArray(f32) {
    var total: usize = 1;
    for (shape) |s| {
        total *= s;
    }
    const data = try allocator.alloc(f32, total);
    @memset(data, 1.0);
    const shape_copy = try allocator.dupe(usize, shape);
    const strides = try core.computeStrides(allocator, shape_copy);
    return NdArray(f32){
        .data = data,
        .shape = shape_copy,
        .strides = strides,
        .ndim = shape.len,
        .allocator = allocator,
    };
}

pub fn addF32(allocator: Allocator, a: NdArray(f32), b: NdArray(f32)) !NdArray(f32) {
    const n = a.data.len;
    const result = try allocator.alloc(f32, n);
    for (0..n) |i| {
        result[i] = a.data[i] + b.data[i];
    }
    const shape = try allocator.dupe(usize, a.shape);
    const strides = try core.computeStrides(allocator, shape);
    return NdArray(f32){
        .data = result,
        .shape = shape,
        .strides = strides,
        .ndim = a.ndim,
        .allocator = allocator,
    };
}

pub fn subF32(allocator: Allocator, a: NdArray(f32), b: NdArray(f32)) !NdArray(f32) {
    const n = a.data.len;
    const result = try allocator.alloc(f32, n);
    for (0..n) |i| {
        result[i] = a.data[i] - b.data[i];
    }
    const shape = try allocator.dupe(usize, a.shape);
    const strides = try core.computeStrides(allocator, shape);
    return NdArray(f32){
        .data = result,
        .shape = shape,
        .strides = strides,
        .ndim = a.ndim,
        .allocator = allocator,
    };
}

pub fn mulF32(allocator: Allocator, a: NdArray(f32), b: NdArray(f32)) !NdArray(f32) {
    const n = a.data.len;
    const result = try allocator.alloc(f32, n);
    for (0..n) |i| {
        result[i] = a.data[i] * b.data[i];
    }
    const shape = try allocator.dupe(usize, a.shape);
    const strides = try core.computeStrides(allocator, shape);
    return NdArray(f32){
        .data = result,
        .shape = shape,
        .strides = strides,
        .ndim = a.ndim,
        .allocator = allocator,
    };
}

pub fn divF32(allocator: Allocator, a: NdArray(f32), b: NdArray(f32)) !NdArray(f32) {
    const n = a.data.len;
    const result = try allocator.alloc(f32, n);
    for (0..n) |i| {
        result[i] = a.data[i] / b.data[i];
    }
    const shape = try allocator.dupe(usize, a.shape);
    const strides = try core.computeStrides(allocator, shape);
    return NdArray(f32){
        .data = result,
        .shape = shape,
        .strides = strides,
        .ndim = a.ndim,
        .allocator = allocator,
    };
}

pub fn maximumF32(allocator: Allocator, a: NdArray(f32), b: NdArray(f32)) !NdArray(f32) {
    const n = a.data.len;
    const result = try allocator.alloc(f32, n);
    for (0..n) |i| {
        result[i] = core.maxF32(a.data[i], b.data[i]);
    }
    const shape = try allocator.dupe(usize, a.shape);
    const strides = try core.computeStrides(allocator, shape);
    return NdArray(f32){
        .data = result,
        .shape = shape,
        .strides = strides,
        .ndim = a.ndim,
        .allocator = allocator,
    };
}

pub fn minimumF32(allocator: Allocator, a: NdArray(f32), b: NdArray(f32)) !NdArray(f32) {
    const n = a.data.len;
    const result = try allocator.alloc(f32, n);
    for (0..n) |i| {
        result[i] = core.minF32(a.data[i], b.data[i]);
    }
    const shape = try allocator.dupe(usize, a.shape);
    const strides = try core.computeStrides(allocator, shape);
    return NdArray(f32){
        .data = result,
        .shape = shape,
        .strides = strides,
        .ndim = a.ndim,
        .allocator = allocator,
    };
}

pub fn matmulF32(allocator: Allocator, a: NdArray(f32), b: NdArray(f32)) !NdArray(f32) {
    const M = a.shape[0];
    const K = a.shape[1];
    const N = b.shape[1];

    const result_data = try allocator.alloc(f32, M * N);

    for (0..M) |i| {
        for (0..N) |j| {
            var sum: f32 = 0.0;
            for (0..K) |k| {
                sum += a.data[i * K + k] * b.data[k * N + j];
            }
            result_data[i * N + j] = sum;
        }
    }

    const shape = try allocator.alloc(usize, 2);
    shape[0] = M;
    shape[1] = N;
    const strides = try core.computeStrides(allocator, shape);
    return NdArray(f32){
        .data = result_data,
        .shape = shape,
        .strides = strides,
        .ndim = 2,
        .allocator = allocator,
    };
}

pub fn dotF32(a: NdArray(f32), b: NdArray(f32)) f32 {
    const n = a.data.len;
    var sum: f32 = 0.0;
    for (0..n) |i| {
        sum += a.data[i] * b.data[i];
    }
    return sum;
}

pub fn transposeF32(allocator: Allocator, a: NdArray(f32)) !NdArray(f32) {
    if (a.ndim == 1) return a;
    if (a.ndim == 2) {
        const rows = a.shape[0];
        const cols = a.shape[1];
        const result_data = try allocator.alloc(f32, rows * cols);
        for (0..rows) |i| {
            for (0..cols) |j| {
                result_data[j * rows + i] = a.data[i * cols + j];
            }
        }
        const shape = try allocator.alloc(usize, 2);
        shape[0] = cols;
        shape[1] = rows;
        const strides = try core.computeStrides(allocator, shape);
        return NdArray(f32){
            .data = result_data,
            .shape = shape,
            .strides = strides,
            .ndim = 2,
            .allocator = allocator,
        };
    }
    return a;
}

pub fn reshapeF32(allocator: Allocator, a: NdArray(f32), new_shape: []const usize) !NdArray(f32) {
    const shape = try allocator.dupe(usize, new_shape);
    const strides = try core.computeStrides(allocator, shape);
    return NdArray(f32){
        .data = a.data,
        .shape = shape,
        .strides = strides,
        .ndim = new_shape.len,
        .allocator = allocator,
    };
}

pub fn flattenF32(allocator: Allocator, a: NdArray(f32)) !NdArray(f32) {
    const shape = try allocator.alloc(usize, 1);
    shape[0] = a.data.len;
    const strides = try core.computeStrides(allocator, shape);
    return NdArray(f32){
        .data = a.data,
        .shape = shape,
        .strides = strides,
        .ndim = 1,
        .allocator = allocator,
    };
}

pub fn sumF32(a: NdArray(f32)) f32 {
    var total: f32 = 0.0;
    for (a.data) |val| {
        total += val;
    }
    return total;
}

pub fn meanF32(a: NdArray(f32)) f32 {
    const n: f32 = @floatFromInt(a.data.len);
    if (n == 0) return 0.0;
    return sumF32(a) / n;
}

pub fn varF32(a: NdArray(f32)) f32 {
    const n: f32 = @floatFromInt(a.data.len);
    if (n <= 1) return 0.0;
    const m = meanF32(a);
    var total: f32 = 0.0;
    for (a.data) |val| {
        const d = val - m;
        total += d * d;
    }
    return total / n;
}

pub fn stdF32(a: NdArray(f32)) f32 {
    return @sqrt(varF32(a));
}

pub fn argmaxF32(a: NdArray(f32)) i32 {
    if (a.data.len == 0) return 0;
    var best_idx: i32 = 0;
    var best_val = a.data[0];
    for (a.data[1..], 1..) |val, i| {
        if (val > best_val) {
            best_val = val;
            best_idx = @intCast(i);
        }
    }
    return best_idx;
}

pub fn argminF32(a: NdArray(f32)) i32 {
    if (a.data.len == 0) return 0;
    var best_idx: i32 = 0;
    var best_val = a.data[0];
    for (a.data[1..], 1..) |val, i| {
        if (val < best_val) {
            best_val = val;
            best_idx = @intCast(i);
        }
    }
    return best_idx;
}

pub fn absF32(allocator: Allocator, a: NdArray(f32)) !NdArray(f32) {
    const n = a.data.len;
    const result = try allocator.alloc(f32, n);
    for (0..n) |i| {
        result[i] = absF32Scalar(a.data[i]);
    }
    const shape = try allocator.dupe(usize, a.shape);
    const strides = try core.computeStrides(allocator, shape);
    return NdArray(f32){
        .data = result,
        .shape = shape,
        .strides = strides,
        .ndim = a.ndim,
        .allocator = allocator,
    };
}

pub fn absF32Scalar(x: f32) f32 {
    return if (x >= 0) x else -x;
}

pub fn sqrtF32(allocator: Allocator, a: NdArray(f32)) !NdArray(f32) {
    const n = a.data.len;
    const result = try allocator.alloc(f32, n);
    for (0..n) |i| {
        result[i] = @sqrt(a.data[i]);
    }
    const shape = try allocator.dupe(usize, a.shape);
    const strides = try core.computeStrides(allocator, shape);
    return NdArray(f32){
        .data = result,
        .shape = shape,
        .strides = strides,
        .ndim = a.ndim,
        .allocator = allocator,
    };
}

pub fn expF32(allocator: Allocator, a: NdArray(f32)) !NdArray(f32) {
    const n = a.data.len;
    const result = try allocator.alloc(f32, n);
    for (0..n) |i| {
        result[i] = @exp(a.data[i]);
    }
    const shape = try allocator.dupe(usize, a.shape);
    const strides = try core.computeStrides(allocator, shape);
    return NdArray(f32){
        .data = result,
        .shape = shape,
        .strides = strides,
        .ndim = a.ndim,
        .allocator = allocator,
    };
}

pub fn logF32(allocator: Allocator, a: NdArray(f32)) !NdArray(f32) {
    const n = a.data.len;
    const result = try allocator.alloc(f32, n);
    for (0..n) |i| {
        result[i] = @log(a.data[i]);
    }
    const shape = try allocator.dupe(usize, a.shape);
    const strides = try core.computeStrides(allocator, shape);
    return NdArray(f32){
        .data = result,
        .shape = shape,
        .strides = strides,
        .ndim = a.ndim,
        .allocator = allocator,
    };
}

pub fn clipF32(allocator: Allocator, a: NdArray(f32), lo: f32, hi: f32) !NdArray(f32) {
    const n = a.data.len;
    const result = try allocator.alloc(f32, n);
    for (0..n) |i| {
        const v = a.data[i];
        result[i] = if (v < lo) lo else if (v > hi) hi else v;
    }
    const shape = try allocator.dupe(usize, a.shape);
    const strides = try core.computeStrides(allocator, shape);
    return NdArray(f32){
        .data = result,
        .shape = shape,
        .strides = strides,
        .ndim = a.ndim,
        .allocator = allocator,
    };
}

pub fn sortF32(allocator: Allocator, a: NdArray(f32)) !NdArray(f32) {
    const n = a.data.len;
    const result = try allocator.alloc(f32, n);
    @memcpy(result, a.data);
    std.mem.sort(f32, result, {}, std.sort.asc(f32));
    const shape = try allocator.dupe(usize, a.shape);
    const strides = try core.computeStrides(allocator, shape);
    return NdArray(f32){
        .data = result,
        .shape = shape,
        .strides = strides,
        .ndim = a.ndim,
        .allocator = allocator,
    };
}

pub fn linspaceF32(allocator: Allocator, start_: f32, stop: f32, num: i32) !NdArray(f32) {
    const n: usize = @intCast(num);
    const result = try allocator.alloc(f32, n);
    if (num <= 1) {
        if (num == 1) result[0] = start_;
    } else {
        const step = (stop - start_) / @as(f32, @floatFromInt(num - 1));
        for (0..n) |i| {
            result[i] = start_ + step * @as(f32, @floatFromInt(i));
        }
    }
    const shape = try allocator.alloc(usize, 1);
    shape[0] = n;
    const strides = try core.computeStrides(allocator, shape);
    return NdArray(f32){
        .data = result,
        .shape = shape,
        .strides = strides,
        .ndim = 1,
        .allocator = allocator,
    };
}

pub fn arangeF32(allocator: Allocator, start_: f32, stop: f32, step: f32) !NdArray(f32) {
    var result = std.ArrayList(f32).init(allocator);
    defer result.deinit();
    var v = start_;
    while (v < stop) : (v += step) {
        try result.append(v);
    }
    const data = try result.toOwnedSlice();
    const shape = try allocator.alloc(usize, 1);
    shape[0] = data.len;
    const strides = try core.computeStrides(allocator, shape);
    return NdArray(f32){
        .data = data,
        .shape = shape,
        .strides = strides,
        .ndim = 1,
        .allocator = allocator,
    };
}
