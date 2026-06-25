package sklearn_ops

@(export)
dot_product :: proc(a, b: [^]f32, n: i32) -> f32 {
    s: f32 = 0.0
    for i in 0..<n {
        s = s + a[i] * b[i]
    }
    return s
}

@(export)
euclidean_distance :: proc(a, b: [^]f32, n: i32) -> f32 {
    s: f32 = 0.0
    for i in 0..<n {
        diff: f32 = a[i] - b[i]
        s = s + diff * diff
    }
    return s
}

@(export)
matrix_vector_multiply :: proc(X, w, result: [^]f32, n_rows, n_cols: i32) {
    for i in 0..<n_rows {
        s: f32 = 0.0
        for j in 0..<n_cols {
            s = s + X[i * n_cols + j] * w[j]
        }
        result[i] = s
    }
}

@(export)
sgd_linear_fit :: proc(X, y, w: [^]f32, n_samples, n_features: i32, lr: f32, n_iter: i32) -> f32 {
    b: f32 = 0.0
    for _ in 0..<n_iter {
        for i in 0..<n_samples {
            z: f32 = b
            for j in 0..<n_features {
                z = z + w[j] * X[i * n_features + j]
            }
            err: f32 = z - y[i]
            for j in 0..<n_features {
                w[j] = w[j] - lr * err * X[i * n_features + j]
            }
            b = b - lr * err
        }
    }
    return b
}

@(export)
knn_classify :: proc(X_train, y_train, X_test, result: [^]f32, n_train, n_test, n_features: i32) {
    for i in 0..<n_test {
        best_d: f32 = 1000000.0
        best_label: f32 = 0.0
        for t in 0..<n_train {
            d: f32 = 0.0
            for j in 0..<n_features {
                diff: f32 = X_test[i * n_features + j] - X_train[t * n_features + j]
                d = d + diff * diff
            }
            if d < best_d {
                best_d = d
                best_label = y_train[t]
            }
        }
        result[i] = best_label
    }
}

@(export)
kmeans_assign :: proc(X, centers, labels: [^]f32, n_samples, n_features, k: i32) {
    for i in 0..<n_samples {
        best_c: i32 = 0
        best_d: f32 = 1000000.0
        for c in 0..<k {
            d: f32 = 0.0
            for j in 0..<n_features {
                diff: f32 = X[i * n_features + j] - centers[c * n_features + j]
                d = d + diff * diff
            }
            if d < best_d {
                best_d = d
                best_c = c
            }
        }
        labels[i] = f32(best_c)
    }
}

@(export)
pca_transform :: proc(X, components, mean, result: [^]f32, n_samples, n_features, n_components: i32) {
    for i in 0..<n_samples {
        for c in 0..<n_components {
            s: f32 = 0.0
            for j in 0..<n_features {
                s = s + (X[i * n_features + j] - mean[j]) * components[c * n_features + j]
            }
            result[i * n_components + c] = s
        }
    }
}
