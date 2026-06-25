from __future__ import annotations

from ..ndlib import NdArray, array
from .base import ClassifierMixin, RegressorMixin


class KNeighborsClassifier(ClassifierMixin):
    def __init__(self, n_neighbors: int = 5) -> None:
        self.n_neighbors = n_neighbors
        self._X_train: NdArray | None = None
        self._y_train: NdArray | None = None
        self.classes_: list[float] = []
        self.n_features_in_: int = 0

    def fit(self, X: NdArray, y: NdArray) -> KNeighborsClassifier:
        self._X_train = X
        self._y_train = y
        self.n_features_in_ = int(X.shape[1])
        n = int(y.shape[0])
        seen: list[float] = []
        for i in range(n):
            val = float(y.data.flat[i])
            found = False
            for s in seen:
                if s == val:
                    found = True
                    break
            if not found:
                seen.append(val)
        self.classes_ = seen
        return self

    def _euclidean_distances(self, x: list[float]) -> list[tuple[float, float]]:
        n_train = int(self._X_train.shape[0])
        dists: list[tuple[float, float]] = []
        for i in range(n_train):
            d = 0.0
            for j in range(self.n_features_in_):
                diff = x[j] - float(self._X_train.data.flat[i * self.n_features_in_ + j])
                d += diff * diff
            dists.append((d, float(self._y_train.data.flat[i])))
        for i in range(len(dists)):
            for j in range(i + 1, len(dists)):
                if dists[i][0] > dists[j][0]:
                    dists[i], dists[j] = dists[j], dists[i]
        return dists[: self.n_neighbors]

    def predict(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        result = [0.0] * n
        for i in range(n):
            x = [float(X.data.flat[i * self.n_features_in_ + j]) for j in range(self.n_features_in_)]
            neighbors = self._euclidean_distances(x)

            votes: dict[float, float] = {}
            for _, label in neighbors:
                if label in votes:
                    votes[label] += 1.0
                else:
                    votes[label] = 1.0

            best_label = 0.0
            best_count = -1.0
            for label, count in votes.items():
                if count > best_count:
                    best_count = count
                    best_label = label
            result[i] = best_label
        return array(result)


class KNeighborsRegressor(RegressorMixin):
    def __init__(self, n_neighbors: int = 5) -> None:
        self.n_neighbors = n_neighbors
        self._X_train: NdArray | None = None
        self._y_train: NdArray | None = None
        self.n_features_in_: int = 0

    def fit(self, X: NdArray, y: NdArray) -> KNeighborsRegressor:
        self._X_train = X
        self._y_train = y
        self.n_features_in_ = int(X.shape[1])
        return self

    def _euclidean_distances(self, x: list[float]) -> list[tuple[float, float]]:
        n_train = int(self._X_train.shape[0])
        dists: list[tuple[float, float]] = []
        for i in range(n_train):
            d = 0.0
            for j in range(self.n_features_in_):
                diff = x[j] - float(self._X_train.data.flat[i * self.n_features_in_ + j])
                d += diff * diff
            dists.append((d, float(self._y_train.data.flat[i])))
        for i in range(len(dists)):
            for j in range(i + 1, len(dists)):
                if dists[i][0] > dists[j][0]:
                    dists[i], dists[j] = dists[j], dists[i]
        return dists[: self.n_neighbors]

    def predict(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        result = [0.0] * n
        for i in range(n):
            x = [float(X.data.flat[i * self.n_features_in_ + j]) for j in range(self.n_features_in_)]
            neighbors = self._euclidean_distances(x)
            total = 0.0
            for _, val in neighbors:
                total += val
            result[i] = total / float(len(neighbors))
        return array(result)
