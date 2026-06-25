from __future__ import annotations

import math

from ..ndlib import NdArray, array
from .base import ClassifierMixin


class GaussianNB(ClassifierMixin):
    def __init__(self) -> None:
        self.classes_: list[float] = []
        self.class_prior_: NdArray | None = None
        self.theta_: NdArray | None = None
        self.var_: NdArray | None = None
        self.n_features_in_: int = 0
        self.class_count_: NdArray | None = None

    def fit(self, X: NdArray, y: NdArray) -> GaussianNB:
        n_samples = int(X.shape[0])
        self.n_features_in_ = int(X.shape[1])

        seen: list[float] = []
        counts: list[int] = []
        for i in range(n_samples):
            val = float(y.data.flat[i])
            found = False
            for j, s in enumerate(seen):
                if s == val:
                    counts[j] += 1
                    found = True
                    break
            if not found:
                seen.append(val)
                counts.append(1)
        self.classes_ = seen
        n_classes = len(seen)

        count_arr = [float(c) for c in counts]
        self.class_count_ = array(count_arr)
        total = float(n_samples)
        prior = [c / total for c in count_arr]
        self.class_prior_ = array(prior)

        theta = [0.0] * (n_classes * self.n_features_in_)
        var = [0.0] * (n_classes * self.n_features_in_)

        for c_idx in range(n_classes):
            class_label = seen[c_idx]
            class_count = float(counts[c_idx])
            for j in range(self.n_features_in_):
                s = 0.0
                s2 = 0.0
                cnt = 0
                for i in range(n_samples):
                    if float(y.data.flat[i]) == class_label:
                        v = float(X.data.flat[i * self.n_features_in_ + j])
                        s += v
                        cnt += 1
                mean = s / class_count if class_count > 0 else 0.0
                theta[c_idx * self.n_features_in_ + j] = mean
                for i in range(n_samples):
                    if float(y.data.flat[i]) == class_label:
                        v = float(X.data.flat[i * self.n_features_in_ + j]) - mean
                        s2 += v * v
                var[c_idx * self.n_features_in_ + j] = s2 / class_count if class_count > 0 else 1e-9

        self.theta_ = NdArray.from_numpy(__import__("numpy").array(theta, dtype=__import__("numpy").float32).reshape((n_classes, self.n_features_in_)))
        self.var_ = NdArray.from_numpy(__import__("numpy").array(var, dtype=__import__("numpy").float32).reshape((n_classes, self.n_features_in_)))
        return self

    def _log_likelihood(self, x: list[float], c_idx: int) -> float:
        n_classes = len(self.classes_)
        log_prior = math.log(float(self.class_prior_.data.flat[c_idx]))
        ll = log_prior
        for j in range(self.n_features_in_):
            mu = float(self.theta_.data.flat[c_idx * self.n_features_in_ + j])
            var = float(self.var_.data.flat[c_idx * self.n_features_in_ + j])
            if var < 1e-9:
                var = 1e-9
            ll += -0.5 * math.log(2.0 * math.pi * var) - (x[j] - mu) ** 2 / (2.0 * var)
        return ll

    def predict(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        n_classes = len(self.classes_)
        result = [0.0] * n
        for i in range(n):
            x = [float(X.data.flat[i * self.n_features_in_ + j]) for j in range(self.n_features_in_)]
            best_idx = 0
            best_ll = self._log_likelihood(x, 0)
            for c in range(1, n_classes):
                ll = self._log_likelihood(x, c)
                if ll > best_ll:
                    best_ll = ll
                    best_idx = c
            result[i] = self.classes_[best_idx]
        return array(result)

    def predict_proba(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        n_classes = len(self.classes_)
        proba = [0.0] * (n * n_classes)
        for i in range(n):
            x = [float(X.data.flat[i * self.n_features_in_ + j]) for j in range(self.n_features_in_)]
            lls = [self._log_likelihood(x, c) for c in range(n_classes)]
            max_ll = max(lls)
            exp_lls = [math.exp(ll - max_ll) for ll in lls]
            s = sum(exp_lls)
            for c in range(n_classes):
                proba[i * n_classes + c] = exp_lls[c] / s
        return NdArray.from_numpy(__import__("numpy").array(proba, dtype=__import__("numpy").float32).reshape((n, n_classes)))
