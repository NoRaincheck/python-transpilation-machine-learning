import ndlib


def dot_product(a: NdArray, b: NdArray, n: int) -> float:
    s: float = 0.0
    for i in range(n):
        s = s + a[i] * b[i]
    return s


def euclidean_distance(a: NdArray, b: NdArray, n: int) -> float:
    s: float = 0.0
    for i in range(n):
        diff: float = a[i] - b[i]
        s = s + diff * diff
    return s


def matrix_vector_multiply(X: NdArray, w: NdArray, result: NdArray, n_rows: int, n_cols: int) -> None:
    for i in range(n_rows):
        s: float = 0.0
        for j in range(n_cols):
            s = s + X[i * n_cols + j] * w[j]
        result[i] = s


def sgd_linear_fit(
    X: NdArray, y: NdArray, w: NdArray,
    n_samples: int, n_features: int, lr: float, n_iter: int
) -> float:
    b: float = 0.0
    for _ in range(n_iter):
        for i in range(n_samples):
            z: float = b
            for j in range(n_features):
                z = z + w[j] * X[i * n_features + j]
            err: float = z - y[i]
            for j in range(n_features):
                w[j] = w[j] - lr * err * X[i * n_features + j]
            b = b - lr * err
    return b


def knn_classify(
    X_train: NdArray, y_train: NdArray, X_test: NdArray,
    n_train: int, n_test: int, n_features: int
) -> NdArray:
    result: NdArray = ndlib.zeros({n_test})
    for i in range(n_test):
        best_d: float = 1000000.0
        best_label: float = 0.0
        for t in range(n_train):
            d: float = 0.0
            for j in range(n_features):
                diff: float = X_test[i * n_features + j] - X_train[t * n_features + j]
                d = d + diff * diff
            if d < best_d:
                best_d = d
                best_label = y_train[t]
        result[i] = best_label
    return result


def kmeans_assign(
    X: NdArray, centers: NdArray,
    n_samples: int, n_features: int, k: int
) -> NdArray:
    labels: NdArray = ndlib.zeros({n_samples})
    for i in range(n_samples):
        best_c: int = 0
        best_d: float = 1000000.0
        for c in range(k):
            d: float = 0.0
            for j in range(n_features):
                diff: float = X[i * n_features + j] - centers[c * n_features + j]
                d = d + diff * diff
            if d < best_d:
                best_d = d
                best_c = c
        labels[i] = best_c
    return labels


def kmeans_update_centers(
    X: NdArray, labels: NdArray,
    n_samples: int, n_features: int, k: int
) -> NdArray:
    centers: NdArray = ndlib.zeros({k * n_features})
    counts: NdArray = ndlib.zeros({k})
    for i in range(n_samples):
        c: int = labels[i]
        counts[c] = counts[c] + 1.0
        for j in range(n_features):
            centers[c * n_features + j] = centers[c * n_features + j] + X[i * n_features + j]
    for c in range(k):
        if counts[c] > 0.0:
            for j in range(n_features):
                centers[c * n_features + j] = centers[c * n_features + j] / counts[c]
    return centers


def pca_transform(
    X: NdArray, components: NdArray, mean: NdArray,
    n_samples: int, n_features: int, n_components: int
) -> NdArray:
    result: NdArray = ndlib.zeros({n_samples * n_components})
    for i in range(n_samples):
        for c in range(n_components):
            s: float = 0.0
            for j in range(n_features):
                s = s + (X[i * n_features + j] - mean[j]) * components[c * n_features + j]
            result[i * n_components + c] = s
    return result


def main() -> None:
    pass
