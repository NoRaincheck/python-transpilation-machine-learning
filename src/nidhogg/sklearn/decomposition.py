from __future__ import annotations

from ..ndlib import NdArray, array
from .base import BaseEstimator


class PCA(BaseEstimator):
    def __init__(self, n_components: int | None = None) -> None:
        self.n_components = n_components
        self.components_: NdArray | None = None
        self.mean_: NdArray | None = None
        self.explained_variance_: NdArray | None = None
        self.explained_variance_ratio_: NdArray | None = None
        self.singular_values_: NdArray | None = None
        self.n_features_in_: int = 0
        self.n_components_: int = 0

    def fit(self, X: NdArray, y: NdArray | None = None) -> PCA:
        n_samples = int(X.shape[0])
        self.n_features_in_ = int(X.shape[1])

        if self.n_components is None:
            self.n_components_ = min(n_samples, self.n_features_in_)
        else:
            self.n_components_ = min(self.n_components, min(n_samples, self.n_features_in_))

        self.mean_ = _col_mean(X, self.n_features_in_, n_samples)
        X_centered = _center(X, self.mean_, n_samples, self.n_features_in_)

        cov = _covariance_matrix(X_centered, n_samples, self.n_features_in_)
        eigenvalues, eigenvectors = _power_iteration(cov, self.n_components_, self.n_features_in_)

        self.components_ = NdArray.from_numpy(__import__("numpy").array(eigenvectors, dtype=__import__("numpy").float32).reshape((self.n_components_, self.n_features_in_)))
        self.singular_values_ = array([v ** 0.5 for v in eigenvalues])
        self.explained_variance_ = array(eigenvalues)
        total_var = sum(eigenvalues)
        if total_var > 0:
            self.explained_variance_ratio_ = array([v / total_var for v in eigenvalues])
        else:
            self.explained_variance_ = array(eigenvalues)
            self.explained_variance_ratio_ = array([1.0 / self.n_components_] * self.n_components_)
        return self

    def transform(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        X_centered = _center(X, self.mean_, n, self.n_features_in_)
        result = [0.0] * (n * self.n_components_)
        for i in range(n):
            for c in range(self.n_components_):
                s = 0.0
                for j in range(self.n_features_in_):
                    s += float(X_centered.data.flat[i * self.n_features_in_ + j]) * float(self.components_.data.flat[c * self.n_features_in_ + j])
                result[i * self.n_components_ + c] = s
        return NdArray.from_numpy(__import__("numpy").array(result, dtype=__import__("numpy").float32).reshape((n, self.n_components_)))

    def fit_transform(self, X: NdArray, y: NdArray | None = None) -> NdArray:
        self.fit(X, y)
        return self.transform(X)

    def inverse_transform(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        result = [0.0] * (n * self.n_features_in_)
        for i in range(n):
            for j in range(self.n_features_in_):
                s = 0.0
                for c in range(self.n_components_):
                    s += float(X.data.flat[i * self.n_components_ + c]) * float(self.components_.data.flat[c * self.n_features_in_ + j])
                result[i * self.n_features_in_ + j] = s + float(self.mean_.data.flat[j])
        return NdArray.from_numpy(__import__("numpy").array(result, dtype=__import__("numpy").float32).reshape((n, self.n_features_in_)))


def _col_mean(X: NdArray, n_cols: int, n_rows: int) -> NdArray:
    result = [0.0] * n_cols
    for col in range(n_cols):
        total = 0.0
        for row in range(n_rows):
            total += float(X.data.flat[row * n_cols + col])
        result[col] = total / float(n_rows)
    return array(result)


def _center(X: NdArray, mean: NdArray, n_rows: int, n_cols: int) -> NdArray:
    result = [0.0] * (n_rows * n_cols)
    for i in range(n_rows):
        for j in range(n_cols):
            result[i * n_cols + j] = float(X.data.flat[i * n_cols + j]) - float(mean.data.flat[j])
    return NdArray.from_numpy(__import__("numpy").array(result, dtype=__import__("numpy").float32).reshape((n_rows, n_cols)))


def _covariance_matrix(X: NdArray, n_samples: int, n_features: int) -> list[list[float]]:
    cov = [[0.0] * n_features for _ in range(n_features)]
    for i in range(n_features):
        for j in range(i, n_features):
            s = 0.0
            for k in range(n_samples):
                s += float(X.data.flat[k * n_features + i]) * float(X.data.flat[k * n_features + j])
            cov[i][j] = s / float(n_samples)
            cov[j][i] = cov[i][j]
    return cov


def _power_iteration(matrix: list[list[float]], n_components: int, n: int, n_iter: int = 100) -> tuple[list[float], list[float]]:
    eigenvalues: list[float] = []
    eigenvectors_flat: list[float] = []

    M = [list(row) for row in matrix]

    for _comp in range(n_components):
        import random as _random
        _random.seed(42 + _comp)
        b = [_random.random() for _ in range(n)]

        for _ in range(n_iter):
            Mb = [0.0] * n
            for i in range(n):
                s = 0.0
                for j in range(n):
                    s += M[i][j] * b[j]
                Mb[i] = s
            norm = 0.0
            for v in Mb:
                norm += v * v
            norm = norm ** 0.5
            if norm > 1e-10:
                b = [v / norm for v in Mb]

        Mb = [0.0] * n
        for i in range(n):
            s = 0.0
            for j in range(n):
                s += M[i][j] * b[j]
            Mb[i] = s
        eigenvalue = 0.0
        for i in range(n):
            eigenvalue += b[i] * Mb[i]
        eigenvalues.append(eigenvalue)

        for i in range(n):
            eigenvectors_flat.append(b[i])

        for i in range(n):
            for j in range(n):
                M[i][j] -= eigenvalue * b[i] * b[j]

    return eigenvalues, eigenvectors_flat
