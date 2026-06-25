from __future__ import annotations

import math

from ..ndlib import NdArray, array
from .base import ClassifierMixin, RegressorMixin


class LinearRegression(RegressorMixin):
    def __init__(self, lr: float = 0.01, n_iter: int = 1000) -> None:
        self.lr = lr
        self.n_iter = n_iter
        self.coef_: NdArray | None = None
        self.intercept_: float = 0.0
        self.n_features_in_: int = 0

    def fit(self, X: NdArray, y: NdArray) -> LinearRegression:
        n_samples = int(X.shape[0])
        self.n_features_in_ = int(X.shape[1])
        w = [0.0] * self.n_features_in_
        b = 0.0

        for _ in range(self.n_iter):
            for i in range(n_samples):
                z = b
                for j in range(self.n_features_in_):
                    z += w[j] * float(X.data.flat[i * self.n_features_in_ + j])
                err = z - float(y.data.flat[i])
                for j in range(self.n_features_in_):
                    w[j] -= self.lr * err * float(X.data.flat[i * self.n_features_in_ + j])
                b -= self.lr * err

        self.coef_ = array(w)
        self.intercept_ = b
        return self

    def predict(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        result = [0.0] * n
        for i in range(n):
            pred = self.intercept_
            for j in range(self.n_features_in_):
                pred += float(self.coef_.data.flat[j]) * float(X.data.flat[i * self.n_features_in_ + j])
            result[i] = pred
        return array(result)


class Ridge(RegressorMixin):
    def __init__(self, alpha: float = 1.0, lr: float = 0.01, n_iter: int = 1000) -> None:
        self.alpha = alpha
        self.lr = lr
        self.n_iter = n_iter
        self.coef_: NdArray | None = None
        self.intercept_: float = 0.0
        self.n_features_in_: int = 0

    def fit(self, X: NdArray, y: NdArray) -> Ridge:
        n_samples = int(X.shape[0])
        self.n_features_in_ = int(X.shape[1])
        w = [0.0] * self.n_features_in_
        b = 0.0

        for _ in range(self.n_iter):
            for i in range(n_samples):
                z = b
                for j in range(self.n_features_in_):
                    z += w[j] * float(X.data.flat[i * self.n_features_in_ + j])
                err = z - float(y.data.flat[i])
                for j in range(self.n_features_in_):
                    w[j] -= self.lr * (err * float(X.data.flat[i * self.n_features_in_ + j]) + self.alpha * w[j])
                b -= self.lr * err

        self.coef_ = array(w)
        self.intercept_ = b
        return self

    def predict(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        result = [0.0] * n
        for i in range(n):
            pred = self.intercept_
            for j in range(self.n_features_in_):
                pred += float(self.coef_.data.flat[j]) * float(X.data.flat[i * self.n_features_in_ + j])
            result[i] = pred
        return array(result)


class LogisticRegression(ClassifierMixin):
    def __init__(self, lr: float = 0.1, n_iter: int = 100) -> None:
        self.lr = lr
        self.n_iter = n_iter
        self.coef_: NdArray | None = None
        self.intercept_: float = 0.0
        self.n_features_in_: int = 0
        self.classes_: list[float] = []

    def _sigmoid(self, z: float) -> float:
        if z >= 0:
            ez = math.exp(-z)
            return 1.0 / (1.0 + ez)
        ez = math.exp(z)
        return ez / (1.0 + ez)

    def fit(self, X: NdArray, y: NdArray) -> LogisticRegression:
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

        if len(self.classes_) == 2:
            self._fit_binary(X, y)
        else:
            self._fit_multiclass(X, y)
        return self

    def _fit_binary(self, X: NdArray, y: NdArray) -> None:
        n_samples = int(X.shape[0])
        w = [0.0] * self.n_features_in_
        b = 0.0

        for _ in range(self.n_iter):
            for i in range(n_samples):
                z = b
                for j in range(self.n_features_in_):
                    z += w[j] * float(X.data.flat[i * self.n_features_in_ + j])
                p = self._sigmoid(z)
                target = float(y.data.flat[i])
                if self.classes_[0] != 0.0:
                    target = 1.0 if target == self.classes_[1] else 0.0
                err = p - target
                for j in range(self.n_features_in_):
                    w[j] -= self.lr * err * float(X.data.flat[i * self.n_features_in_ + j])
                b -= self.lr * err

        self.coef_ = array(w)
        self.intercept_ = b

    def _fit_multiclass(self, X: NdArray, y: NdArray) -> None:
        n_samples = int(X.shape[0])
        n_classes = len(self.classes_)
        all_w = []
        all_b = []

        for c_idx in range(n_classes):
            w = [0.0] * self.n_features_in_
            b = 0.0
            for _ in range(self.n_iter):
                for i in range(n_samples):
                    z = b
                    for j in range(self.n_features_in_):
                        z += w[j] * float(X.data.flat[i * self.n_features_in_ + j])
                    p = self._sigmoid(z)
                    target = 1.0 if float(y.data.flat[i]) == self.classes_[c_idx] else 0.0
                    err = p - target
                    for j in range(self.n_features_in_):
                        w[j] -= self.lr * err * float(X.data.flat[i * self.n_features_in_ + j])
                    b -= self.lr * err
            all_w.append(w)
            all_b.append(b)

        flat_w = []
        for w in all_w:
            for v in w:
                flat_w.append(v)
        self.coef_ = NdArray.from_numpy(__import__("numpy").array(flat_w, dtype=__import__("numpy").float32).reshape((n_classes, self.n_features_in_)))
        self.intercept_ = all_b[0]

    def predict_proba(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        if len(self.classes_) == 2:
            proba = [0.0] * (n * 2)
            for i in range(n):
                z = self.intercept_
                for j in range(self.n_features_in_):
                    z += float(self.coef_.data.flat[j]) * float(X.data.flat[i * self.n_features_in_ + j])
                p = self._sigmoid(z)
                proba[i * 2] = 1.0 - p
                proba[i * 2 + 1] = p
            return NdArray.from_numpy(__import__("numpy").array(proba, dtype=__import__("numpy").float32).reshape((n, 2)))
        else:
            n_classes = len(self.classes_)
            proba = [0.0] * (n * n_classes)
            for i in range(n):
                for c in range(n_classes):
                    z = 0.0
                    for j in range(self.n_features_in_):
                        z += float(self.coef_.data.flat[c * self.n_features_in_ + j]) * float(X.data.flat[i * self.n_features_in_ + j])
                    proba[i * n_classes + c] = self._sigmoid(z)
            return NdArray.from_numpy(__import__("numpy").array(proba, dtype=__import__("numpy").float32).reshape((n, n_classes)))

    def predict(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        if len(self.classes_) == 2:
            proba = self.predict_proba(X)
            result = [0.0] * n
            for i in range(n):
                p1 = float(proba.data.flat[i * 2 + 1])
                result[i] = self.classes_[1] if p1 >= 0.5 else self.classes_[0]
            return array(result)
        else:
            proba = self.predict_proba(X)
            n_classes = len(self.classes_)
            result = [0.0] * n
            for i in range(n):
                best_idx = 0
                best_val = float(proba.data.flat[i * n_classes])
                for c in range(1, n_classes):
                    v = float(proba.data.flat[i * n_classes + c])
                    if v > best_val:
                        best_val = v
                        best_idx = c
                result[i] = self.classes_[best_idx]
            return array(result)

    def score(self, X: NdArray, y: NdArray) -> float:
        predictions = self.predict(X)
        n = int(y.shape[0])
        correct = 0.0
        for i in range(n):
            if float(predictions.data.flat[i]) == float(y.data.flat[i]):
                correct += 1.0
        return correct / float(n)


class SGDClassifier(ClassifierMixin):
    def __init__(self, lr: float = 0.01, n_iter: int = 100) -> None:
        self.lr = lr
        self.n_iter = n_iter
        self.coef_: NdArray | None = None
        self.intercept_: float = 0.0
        self.n_features_in_: int = 0
        self.classes_: list[float] = []

    def fit(self, X: NdArray, y: NdArray) -> SGDClassifier:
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

        for _ in range(self.n_iter):
            for i in range(n_samples):
                z = b
                for j in range(self.n_features_in_):
                    z += w[j] * float(X.data.flat[i * self.n_features_in_ + j])
                pred = 1.0 if z >= 0.0 else 0.0
                target = float(y.data.flat[i])
                if self.classes_[0] != 0.0:
                    target = 1.0 if target == self.classes_[1] else 0.0
                err = pred - target
                for j in range(self.n_features_in_):
                    w[j] -= self.lr * err * float(X.data.flat[i * self.n_features_in_ + j])
                b -= self.lr * err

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
            pred = 1.0 if z >= 0.0 else 0.0
            result[i] = self.classes_[int(pred)] if int(pred) < len(self.classes_) else self.classes_[-1]
        return array(result)


class Perceptron(ClassifierMixin):
    def __init__(self, lr: float = 1.0, n_iter: int = 10) -> None:
        self.lr = lr
        self.n_iter = n_iter
        self.coef_: NdArray | None = None
        self.intercept_: float = 0.0
        self.n_features_in_: int = 0
        self.classes_: list[float] = []

    def fit(self, X: NdArray, y: NdArray) -> Perceptron:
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

        for _ in range(self.n_iter):
            for i in range(n_samples):
                z = b
                for j in range(self.n_features_in_):
                    z += w[j] * float(X.data.flat[i * self.n_features_in_ + j])
                pred = 1.0 if z >= 0.0 else 0.0
                target = float(y.data.flat[i])
                if self.classes_[0] != 0.0:
                    target = 1.0 if target == self.classes_[1] else 0.0
                err = target - pred
                for j in range(self.n_features_in_):
                    w[j] += self.lr * err * float(X.data.flat[i * self.n_features_in_ + j])
                b += self.lr * err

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
            pred = 1.0 if z >= 0.0 else 0.0
            result[i] = self.classes_[int(pred)] if int(pred) < len(self.classes_) else self.classes_[-1]
        return array(result)
