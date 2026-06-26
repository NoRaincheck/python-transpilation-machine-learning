const std = @import("std");

export fn dot_product(a: [*]f32, b: [*]f32, n: i32) f32 {
    var s: f32 = 0.0;
    var i: i32 = 0;
    while (i < n) : (i += 1) {
        s = (s + (a[@intCast(i)] * b[@intCast(i)]));
    }
    return s;
}

export fn euclidean_distance(a: [*]f32, b: [*]f32, n: i32) f32 {
    var s: f32 = 0.0;
    var i: i32 = 0;
    while (i < n) : (i += 1) {
        const diff: f32 = (a[@intCast(i)] - b[@intCast(i)]);
        s = (s + (diff * diff));
    }
    return s;
}

export fn matrix_vector_multiply(X: [*]f32, w: [*]f32, result: [*]f32, n_rows: i32, n_cols: i32) void {
    var i: i32 = 0;
    while (i < n_rows) : (i += 1) {
        var s: f32 = 0.0;
        var j: i32 = 0;
        while (j < n_cols) : (j += 1) {
            s = (s + (X[@intCast(((i * n_cols) + j))] * w[@intCast(j)]));
        }
        result[@intCast(i)] = s;
    }
}

export fn sgd_linear_fit(X: [*]f32, y: [*]f32, w: [*]f32, n_samples: i32, n_features: i32, lr: f32, n_iter: i32) f32 {
    var b: f32 = 0.0;
    var _iter1: i32 = 0;
    while (_iter1 < n_iter) : (_iter1 += 1) {
        var i: i32 = 0;
        while (i < n_samples) : (i += 1) {
            var z: f32 = b;
            var j: i32 = 0;
            while (j < n_features) : (j += 1) {
                z = (z + (w[@intCast(j)] * X[@intCast(((i * n_features) + j))]));
            }
            const err: f32 = (z - y[@intCast(i)]);
            j = 0;
            while (j < n_features) : (j += 1) {
                w[@intCast(j)] = (w[@intCast(j)] - ((lr * err) * X[@intCast(((i * n_features) + j))]));
            }
            b = (b - (lr * err));
        }
    }
    return b;
}

export fn knn_classify(X_train: [*]f32, y_train: [*]f32, X_test: [*]f32, result: [*]f32, n_train: i32, n_test: i32, n_features: i32) void {
    var i: i32 = 0;
    while (i < n_test) : (i += 1) {
        var best_d: f32 = 1000000.0;
        var best_label: f32 = 0.0;
        var t: i32 = 0;
        while (t < n_train) : (t += 1) {
            var d: f32 = 0.0;
            var j: i32 = 0;
            while (j < n_features) : (j += 1) {
                const diff: f32 = (X_test[@intCast(((i * n_features) + j))] - X_train[@intCast(((t * n_features) + j))]);
                d = (d + (diff * diff));
            }
            if ((d < best_d)) {
                best_d = d;
                best_label = y_train[@intCast(t)];
            }
        }
        result[@intCast(i)] = best_label;
    }
}

export fn kmeans_assign(X: [*]f32, centers: [*]f32, labels: [*]f32, n_samples: i32, n_features: i32, k: i32) void {
    var i: i32 = 0;
    while (i < n_samples) : (i += 1) {
        var best_c: i32 = 0;
        var best_d: f32 = 1000000.0;
        var c: i32 = 0;
        while (c < k) : (c += 1) {
            var d: f32 = 0.0;
            var j: i32 = 0;
            while (j < n_features) : (j += 1) {
                const diff: f32 = (X[@intCast(((i * n_features) + j))] - centers[@intCast(((c * n_features) + j))]);
                d = (d + (diff * diff));
            }
            if ((d < best_d)) {
                best_d = d;
                best_c = c;
            }
        }
        labels[@intCast(i)] = @as(f32, @floatFromInt(best_c));
    }
}

export fn pca_transform(X: [*]f32, components: [*]f32, mean: [*]f32, result: [*]f32, n_samples: i32, n_features: i32, n_components: i32) void {
    var i: i32 = 0;
    while (i < n_samples) : (i += 1) {
        var c: i32 = 0;
        while (c < n_components) : (c += 1) {
            var s: f32 = 0.0;
            var j: i32 = 0;
            while (j < n_features) : (j += 1) {
                s = (s + ((X[@intCast(((i * n_features) + j))] - mean[@intCast(j)]) * components[@intCast(((c * n_features) + j))]));
            }
            result[@intCast(((i * n_components) + c))] = s;
        }
    }
}

pub fn main() !void {
    _ = 0;
}
