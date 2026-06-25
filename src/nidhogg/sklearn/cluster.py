from __future__ import annotations

from ..ndlib import NdArray, array
from .base import BaseEstimator


class KMeans(BaseEstimator):
    def __init__(self, n_clusters: int = 8, n_init: int = 10, max_iter: int = 300, random_state: int | None = None) -> None:
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state
        self.cluster_centers_: NdArray | None = None
        self.labels_: NdArray | None = None
        self.inertia_: float = 0.0
        self.n_features_in_: int = 0
        self.n_iter_: int = 0

    def fit(self, X: NdArray, y: NdArray | None = None) -> KMeans:
        n_samples = int(X.shape[0])
        self.n_features_in_ = int(X.shape[1])
        k = self.n_clusters

        best_centers: list[list[float]] = []
        best_inertia = float("inf")
        best_labels: list[float] = []

        for _init in range(self.n_init):
            centers = self._kmeanspp_init(X, n_samples)
            labels = [0.0] * n_samples

            for iteration in range(self.max_iter):
                changed = False
                for i in range(n_samples):
                    best_c = 0
                    best_d = float("inf")
                    for c in range(k):
                        d = 0.0
                        for j in range(self.n_features_in_):
                            diff = float(X.data.flat[i * self.n_features_in_ + j]) - centers[c][j]
                            d += diff * diff
                        if d < best_d:
                            best_d = d
                            best_c = c
                    if int(labels[i]) != best_c:
                        changed = True
                    labels[i] = float(best_c)

                new_centers = [[0.0] * self.n_features_in_ for _ in range(k)]
                counts = [0] * k
                for i in range(n_samples):
                    c = int(labels[i])
                    counts[c] += 1
                    for j in range(self.n_features_in_):
                        new_centers[c][j] += float(X.data.flat[i * self.n_features_in_ + j])
                for c in range(k):
                    if counts[c] > 0:
                        for j in range(self.n_features_in_):
                            new_centers[c][j] /= float(counts[c])
                    else:
                        new_centers[c] = list(centers[c])
                centers = new_centers
                self.n_iter_ = iteration + 1
                if not changed:
                    break

            inertia = 0.0
            for i in range(n_samples):
                c = int(labels[i])
                for j in range(self.n_features_in_):
                    diff = float(X.data.flat[i * self.n_features_in_ + j]) - centers[c][j]
                    inertia += diff * diff

            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = [list(c) for c in centers]
                best_labels = list(labels)

        self.inertia_ = best_inertia
        flat = []
        for c in best_centers:
            for v in c:
                flat.append(v)
        self.cluster_centers_ = NdArray.from_numpy(__import__("numpy").array(flat, dtype=__import__("numpy").float32).reshape((k, self.n_features_in_)))
        self.labels_ = array(best_labels)
        return self

    def _kmeanspp_init(self, X: NdArray, n_samples: int) -> list[list[float]]:
        import random as _random

        if self.random_state is not None:
            _random.seed(self.random_state)

        centers: list[list[float]] = []
        idx = _random.randint(0, n_samples - 1)
        centers.append([float(X.data.flat[idx * self.n_features_in_ + j]) for j in range(self.n_features_in_)])

        for _ in range(1, self.n_clusters):
            dists = [float("inf")] * n_samples
            for i in range(n_samples):
                for c in centers:
                    d = 0.0
                    for j in range(self.n_features_in_):
                        diff = float(X.data.flat[i * self.n_features_in_ + j]) - c[j]
                        d += diff * diff
                    if d < dists[i]:
                        dists[i] = d
            total = sum(dists)
            r = _random.random() * total
            cumsum = 0.0
            chosen = 0
            for i in range(n_samples):
                cumsum += dists[i]
                if cumsum >= r:
                    chosen = i
                    break
            centers.append([float(X.data.flat[chosen * self.n_features_in_ + j]) for j in range(self.n_features_in_)])

        return centers

    def predict(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        k = self.n_clusters
        result = [0.0] * n
        for i in range(n):
            best_c = 0
            best_d = float("inf")
            for c in range(k):
                d = 0.0
                for j in range(self.n_features_in_):
                    diff = float(X.data.flat[i * self.n_features_in_ + j]) - float(self.cluster_centers_.data.flat[c * self.n_features_in_ + j])
                    d += diff * diff
                if d < best_d:
                    best_d = d
                    best_c = c
            result[i] = float(best_c)
        return array(result)

    def fit_predict(self, X: NdArray, y: NdArray | None = None) -> NdArray:
        self.fit(X, y)
        return self.labels_
