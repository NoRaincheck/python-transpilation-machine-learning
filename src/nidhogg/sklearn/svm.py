from __future__ import annotations

from ..ndlib import NdArray, array
from .base import ClassifierMixin


class SVC(ClassifierMixin):
    def __init__(self, C: float = 1.0, lr: float = 0.01, n_iter: int = 1000) -> None:
        self.C = C
        self.lr = lr
        self.n_iter = n_iter
        self.coef_: NdArray | None = None
        self.intercept_: float = 0.0
        self.n_features_in_: int = 0
        self.classes_: list[float] = []

    def fit(self, X: NdArray, y: NdArray) -> SVC:
        n_samples = int(X.shape[0])
        self.n_features_in_ = int(X.shape[1])
        seen: list[float] = []
        for i in range(n_samples):
            val = float(y.data.flat[i])
            found = False
            for s in seen:
                if s == val:
                    found = True
                    break
            if not found:
                seen.append(val)
        self.classes_ = seen

        w = [0.0] * self.n_features_in_
        b = 0.0

        for epoch in range(self.n_iter):
            lr = self.lr / (1.0 + 0.01 * float(epoch))
            for i in range(n_samples):
                target = 1.0 if float(y.data.flat[i]) == self.classes_[-1] else -1.0
                z = b
                for j in range(self.n_features_in_):
                    z += w[j] * float(X.data.flat[i * self.n_features_in_ + j])

                if target * z < 1.0:
                    for j in range(self.n_features_in_):
                        w[j] += lr * (self.C * target * float(X.data.flat[i * self.n_features_in_ + j]) - w[j] * 0.001)
                    b += lr * self.C * target
                else:
                    for j in range(self.n_features_in_):
                        w[j] -= lr * w[j] * 0.001

        self.coef_ = array(w)
        self.intercept_ = b
        return self

    def predict(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        result = [0.0] * n
        for i in range(n):
            z = self.intercept_
            for j in range(self.n_features_in_):
                z += float(self.coef_.data.flat[j]) * float(X.data.flat[i * self.n_features_in_ + j])
            result[i] = self.classes_[-1] if z >= 0.0 else self.classes_[0]
        return array(result)


class LinearSVC(ClassifierMixin):
    def __init__(self, C: float = 1.0, lr: float = 0.01, n_iter: int = 1000) -> None:
        self.C = C
        self.lr = lr
        self.n_iter = n_iter
        self.coef_: NdArray | None = None
        self.intercept_: float = 0.0
        self.n_features_in_: int = 0
        self.classes_: list[float] = []

    def fit(self, X: NdArray, y: NdArray) -> LinearSVC:
        n_samples = int(X.shape[0])
        self.n_features_in_ = int(X.shape[1])
        seen: list[float] = []
        for i in range(n_samples):
            val = float(y.data.flat[i])
            found = False
            for s in seen:
                if s == val:
                    found = True
                    break
            if not found:
                seen.append(val)
        self.classes_ = seen

        w = [0.0] * self.n_features_in_
        b = 0.0

        for epoch in range(self.n_iter):
            lr = self.lr / (1.0 + 0.01 * float(epoch))
            for i in range(n_samples):
                target = 1.0 if float(y.data.flat[i]) == self.classes_[-1] else -1.0
                z = b
                for j in range(self.n_features_in_):
                    z += w[j] * float(X.data.flat[i * self.n_features_in_ + j])

                if target * z <= 1.0:
                    for j in range(self.n_features_in_):
                        w[j] += lr * (self.C * target * float(X.data.flat[i * self.n_features_in_ + j]) - w[j])
                    b += lr * self.C * target
                else:
                    for j in range(self.n_features_in_):
                        w[j] -= lr * w[j]

        self.coef_ = array(w)
        self.intercept_ = b
        return self

    def predict(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        result = [0.0] * n
        for i in range(n):
            z = self.intercept_
            for j in range(self.n_features_in_):
                z += float(self.coef_.data.flat[j]) * float(X.data.flat[i * self.n_features_in_ + j])
            result[i] = self.classes_[-1] if z >= 0.0 else self.classes_[0]
        return array(result)
