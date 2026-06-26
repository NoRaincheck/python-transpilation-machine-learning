import ast

import pytest

from nidhogg.transpiler.codegen import OdinCodegen


def transpile(source: str) -> str:
    tree = ast.parse(source)
    codegen = OdinCodegen(source_file="test.py")
    return codegen.generate(tree)


class TestLinearModelTranspilable:
    def test_linear_regression_transpilable(self):
        source = """
import ndlib

def predict(X: NdArray, coef: NdArray, intercept: float) -> NdArray:
    n: int = len(X)
    n_features: int = len(coef)
    result: NdArray = ndlib.zeros({n})
    for i in range(n):
        pred: float = intercept
        for j in range(n_features):
            pred = pred + coef[j] * X[i * n_features + j]
        result[i] = pred
    return result
"""
        result = transpile(source)
        assert "predict :: proc" in result
        assert "nidhogg_runtime.zeros_f32" in result
        assert "for i in 0..<n" in result
        assert "for j in 0..<n_features" in result

    def test_logistic_sigmoid_transpilable(self):
        source = """
import ndlib

def sigmoid(z: float) -> float:
    if z >= 0:
        ez: float = 1.0 / (1.0 + 1.0 / ndlib.exp(ndlib.array([z]))[0])
        return ez
    else:
        ezz: float = ndlib.exp(ndlib.array([z]))[0]
        return ezz / (1.0 + ezz)
"""
        result = transpile(source)
        assert "sigmoid :: proc" in result

    def test_distance_computation_transpilable(self):
        source = """
import ndlib

def euclidean_distance(a: NdArray, b: NdArray) -> float:
    n: int = len(a)
    total: float = 0.0
    for i in range(n):
        diff: float = a[i] - b[i]
        total = total + diff * diff
    return total
"""
        result = transpile(source)
        assert "euclidean_distance :: proc" in result
        assert "for i in 0..<n" in result

    def test_kmeans_assign_transpilable(self):
        source = """
import ndlib

def assign_clusters(X: NdArray, centers: NdArray, n_samples: int, n_features: int, k: int) -> NdArray:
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
"""
        result = transpile(source)
        assert "assign_clusters :: proc" in result
        assert "nidhogg_runtime.zeros_f32" in result

    def test_naive_bayes_log_likelihood_transpilable(self):
        source = """
import ndlib
import math

def log_likelihood(x: NdArray, mean: NdArray, var: NdArray, prior: float, n_features: int) -> float:
    ll: float = 0.0
    for j in range(n_features):
        mu: float = mean[j]
        v: float = var[j]
        if v < 0.0000001:
            v = 0.0000001
        ll = ll - 0.5 * math.log(2.0 * 3.14159 * v) - (x[j] - mu) * (x[j] - mu) / (2.0 * v)
    return ll
"""
        result = transpile(source)
        assert "log_likelihood :: proc" in result
        assert "for j in 0..<n_features" in result

    def test_pca_center_transpilable(self):
        source = """
import ndlib

def center_data(X: NdArray, mean: NdArray, n_rows: int, n_cols: int) -> NdArray:
    result: NdArray = ndlib.zeros({n_rows * n_cols})
    for i in range(n_rows):
        for j in range(n_cols):
            result[i * n_cols + j] = X[i * n_cols + j] - mean[j]
    return result
"""
        result = transpile(source)
        assert "center_data :: proc" in result
        assert "nidhogg_runtime.zeros_f32" in result

    def test_standard_scaler_transpilable(self):
        source = """
import ndlib

def standardize(X: NdArray, mean: NdArray, scale: NdArray, n_rows: int, n_cols: int) -> NdArray:
    result: NdArray = ndlib.zeros({n_rows * n_cols})
    for i in range(n_rows):
        for j in range(n_cols):
            result[i * n_cols + j] = (X[i * n_cols + j] - mean[j]) / scale[j]
    return result
"""
        result = transpile(source)
        assert "standardize :: proc" in result

    def test_confusion_matrix_transpilable(self):
        source = """
import ndlib

def confusion_matrix(y_true: NdArray, y_pred: NdArray, n_classes: int) -> NdArray:
    matrix: NdArray = ndlib.zeros({n_classes * n_classes})
    n: int = len(y_true)
    for i in range(n):
        t: int = y_true[i]
        p: int = y_pred[i]
        matrix[t * n_classes + p] = matrix[t * n_classes + p] + 1.0
    return matrix
"""
        result = transpile(source)
        assert "confusion_matrix :: proc" in result
        assert "nidhogg_runtime.zeros_f32" in result

    def test_fold_cross_validation_transpilable(self):
        source = """
import ndlib

def compute_fold_scores(X: NdArray, y: NdArray, train_idx: NdArray, test_idx: NdArray, n_features: int) -> float:
    n_train: int = len(train_idx)
    n_test: int = len(test_idx)
    X_train: NdArray = ndlib.zeros({n_train * n_features})
    y_train: NdArray = ndlib.zeros({n_train})
    for i in range(n_train):
        idx: int = train_idx[i]
        for j in range(n_features):
            X_train[i * n_features + j] = X[idx * n_features + j]
        y_train[i] = y[idx]
    return 0.0
"""
        result = transpile(source)
        assert "compute_fold_scores :: proc" in result

    def test_feature_importance_transpilable(self):
        source = """
import ndlib

def sort_features(coef: NdArray, n_features: int) -> NdArray:
    indices: NdArray = ndlib.zeros({n_features})
    for i in range(n_features):
        indices[i] = i
    for i in range(n_features):
        for j in range(i + 1, n_features):
            if coef[indices[i]] > coef[indices[j]]:
                tmp: float = indices[i]
                indices[i] = indices[j]
                indices[j] = tmp
    return indices
"""
        result = transpile(source)
        assert "sort_features :: proc" in result

    def test_matrix_covariance_transpilable(self):
        source = """
import ndlib

def covariance(X: NdArray, n_samples: int, n_features: int) -> NdArray:
    cov: NdArray = ndlib.zeros({n_features * n_features})
    for i in range(n_features):
        for j in range(i, n_features):
            total: float = 0.0
            for k in range(n_samples):
                total = total + X[k * n_features + i] * X[k * n_features + j]
            cov[i * n_features + j] = total / n_samples
            cov[j * n_features + i] = cov[i * n_features + j]
    return cov
"""
        result = transpile(source)
        assert "covariance :: proc" in result
        assert "nidhogg_runtime.zeros_f32" in result

    def test_power_iteration_transpilable(self):
        source = """
import ndlib

def power_iter(matrix: NdArray, n: int) -> float:
    b: NdArray = ndlib.zeros({n})
    for i in range(n):
        b[i] = 1.0
    for _ in range(100):
        Mb: NdArray = ndlib.zeros({n})
        for i in range(n):
            s: float = 0.0
            for j in range(n):
                s = s + matrix[i * n + j] * b[j]
            Mb[i] = s
        norm: float = 0.0
        for i in range(n):
            norm = norm + Mb[i] * Mb[i]
        norm = ndlib.sqrt(ndlib.array([norm]))[0]
        for i in range(n):
            b[i] = Mb[i] / norm
    eigenvalue: float = 0.0
    for i in range(n):
        s2: float = 0.0
        for j in range(n):
            s2 = s2 + matrix[i * n + j] * b[j]
        eigenvalue = eigenvalue + b[i] * s2
    return eigenvalue
"""
        result = transpile(source)
        assert "power_iter :: proc" in result
        assert "nidhogg_runtime.zeros_f32" in result
        assert "nidhogg_runtime.sqrt_f32" in result

    def test_decision_boundary_transpilable(self):
        source = """
import ndlib

def decision_boundary(X: NdArray, coef: NdArray, intercept: float, n_features: int) -> NdArray:
    n: int = len(X)
    result: NdArray = ndlib.zeros({n})
    for i in range(n):
        z: float = intercept
        for j in range(n_features):
            z = z + coef[j] * X[i * n_features + j]
        if z >= 0.0:
            result[i] = 1.0
        else:
            result[i] = 0.0
    return result
"""
        result = transpile(source)
        assert "decision_boundary :: proc" in result
        assert "if (z >= 0.0)" in result

    def test_batch_gradient_descent_transpilable(self):
        source = """
import ndlib

def batch_gd(X: NdArray, y: NdArray, w: NdArray, lr: float, n_samples: int, n_features: int) -> NdArray:
    for _ in range(100):
        grad: NdArray = ndlib.zeros({n_features})
        for i in range(n_samples):
            z: float = 0.0
            for j in range(n_features):
                z = z + w[j] * X[i * n_features + j]
            err: float = z - y[i]
            for j in range(n_features):
                grad[j] = grad[j] + err * X[i * n_features + j]
        for j in range(n_features):
            w[j] = w[j] - lr * grad[j] / n_samples
    return w
"""
        result = transpile(source)
        assert "batch_gd :: proc" in result

    def test_label_encoding_transpilable(self):
        source = """
import ndlib

def encode_label(y: NdArray, classes: NdArray, n_classes: int) -> NdArray:
    n: int = len(y)
    result: NdArray = ndlib.zeros({n})
    for i in range(n):
        for j in range(n_classes):
            if y[i] == classes[j]:
                result[i] = j
                break
    return result
"""
        result = transpile(source)
        assert "encode_label :: proc" in result

    def test_onehot_encoding_transpilable(self):
        source = """
import ndlib

def onehot(X: NdArray, n_samples: int, n_features: int, n_values: int) -> NdArray:
    result: NdArray = ndlib.zeros({n_samples * n_values})
    for i in range(n_samples):
        idx: int = X[i]
        result[i * n_values + idx] = 1.0
    return result
"""
        result = transpile(source)
        assert "onehot :: proc" in result
        assert "nidhogg_runtime.zeros_f32" in result

    def test_minmax_scaling_transpilable(self):
        source = """
import ndlib

def minmax_scale(X: NdArray, data_min: NdArray, data_range: NdArray, n_rows: int, n_cols: int) -> NdArray:
    result: NdArray = ndlib.zeros({n_rows * n_cols})
    for i in range(n_rows):
        for j in range(n_cols):
            result[i * n_cols + j] = (X[i * n_cols + j] - data_min[j]) / data_range[j]
    return result
"""
        result = transpile(source)
        assert "minmax_scale :: proc" in result

    def test_matrix_transpose_transpilable(self):
        source = """
import ndlib

def transpose_matrix(X: NdArray, rows: int, cols: int) -> NdArray:
    result: NdArray = ndlib.zeros({cols * rows})
    for i in range(rows):
        for j in range(cols):
            result[j * rows + i] = X[i * cols + j]
    return result
"""
        result = transpile(source)
        assert "transpose_matrix :: proc" in result
        assert "nidhogg_runtime.zeros_f32" in result

    def test_feature_selection_transpilable(self):
        source = """
import ndlib

def select_top_k(coef: NdArray, k: int) -> NdArray:
    n: int = len(coef)
    selected: NdArray = ndlib.zeros({k})
    used: NdArray = ndlib.zeros({n})
    for _ in range(k):
        best_idx: int = 0
        best_val: float = -1000000.0
        for i in range(n):
            if used[i] == 0.0:
                if coef[i] > best_val:
                    best_val = coef[i]
                    best_idx = i
        selected[_] = best_idx
        used[best_idx] = 1.0
    return selected
"""
        result = transpile(source)
        assert "select_top_k :: proc" in result
