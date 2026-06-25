from __future__ import annotations

import random as _random

from ..ndlib import NdArray, array
from .base import ClassifierMixin, RegressorMixin
from .tree import DecisionTreeClassifier, DecisionTreeRegressor


class RandomForestClassifier(ClassifierMixin):
    def __init__(self, n_estimators: int = 10, max_depth: int = 10, random_state: int | None = None) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.n_features_in_: int = 0
        self.classes_: list[float] = []
        self._trees: list[DecisionTreeClassifier] = []

    def fit(self, X: NdArray, y: NdArray) -> RandomForestClassifier:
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

        if self.random_state is not None:
            _random.seed(self.random_state)

        self._trees = []
        for _ in range(self.n_estimators):
            n_cols = self.n_features_in_
            boot_idx = [_random.randint(0, n_samples - 1) for _ in range(n_samples)]
            X_boot_data = [0.0] * (n_samples * n_cols)
            y_boot_data = [0.0] * n_samples
            for i, idx in enumerate(boot_idx):
                for j in range(n_cols):
                    X_boot_data[i * n_cols + j] = float(X.data.flat[idx * n_cols + j])
                y_boot_data[i] = float(y.data.flat[idx])
            X_boot = NdArray.from_numpy(__import__("numpy").array(X_boot_data, dtype=__import__("numpy").float32).reshape((n_samples, n_cols)))
            y_boot = array(y_boot_data)
            tree = DecisionTreeClassifier(max_depth=self.max_depth)
            tree.fit(X_boot, y_boot)
            self._trees.append(tree)
        return self

    def predict(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        votes = [[0.0] * len(self.classes_) for _ in range(n)]
        for tree in self._trees:
            pred = tree.predict(X)
            for i in range(n):
                label = float(pred.data.flat[i])
                for c_idx, c in enumerate(self.classes_):
                    if c == label:
                        votes[i][c_idx] += 1.0
                        break

        result = [0.0] * n
        for i in range(n):
            best_idx = 0
            best_count = 0.0
            for c_idx in range(len(self.classes_)):
                if votes[i][c_idx] > best_count:
                    best_count = votes[i][c_idx]
                    best_idx = c_idx
            result[i] = self.classes_[best_idx]
        return array(result)


class RandomForestRegressor(RegressorMixin):
    def __init__(self, n_estimators: int = 10, max_depth: int = 10, random_state: int | None = None) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.n_features_in_: int = 0
        self._trees: list[DecisionTreeRegressor] = []

    def fit(self, X: NdArray, y: NdArray) -> RandomForestRegressor:
        n_samples = int(X.shape[0])
        self.n_features_in_ = int(X.shape[1])

        if self.random_state is not None:
            _random.seed(self.random_state)

        self._trees = []
        for _ in range(self.n_estimators):
            n_cols = self.n_features_in_
            boot_idx = [_random.randint(0, n_samples - 1) for _ in range(n_samples)]
            X_boot_data = [0.0] * (n_samples * n_cols)
            y_boot_data = [0.0] * n_samples
            for i, idx in enumerate(boot_idx):
                for j in range(n_cols):
                    X_boot_data[i * n_cols + j] = float(X.data.flat[idx * n_cols + j])
                y_boot_data[i] = float(y.data.flat[idx])
            X_boot = NdArray.from_numpy(__import__("numpy").array(X_boot_data, dtype=__import__("numpy").float32).reshape((n_samples, n_cols)))
            y_boot = array(y_boot_data)
            tree = DecisionTreeRegressor(max_depth=self.max_depth)
            tree.fit(X_boot, y_boot)
            self._trees.append(tree)
        return self

    def predict(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        result = [0.0] * n
        for tree in self._trees:
            pred = tree.predict(X)
            for i in range(n):
                result[i] += float(pred.data.flat[i])
        nt = float(len(self._trees))
        for i in range(n):
            result[i] /= nt
        return array(result)


class GradientBoostingClassifier(ClassifierMixin):
    def __init__(self, n_estimators: int = 10, learning_rate: float = 0.1, max_depth: int = 3) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.n_features_in_: int = 0
        self.classes_: list[float] = []
        self._initial_prediction: float = 0.0
        self._trees: list[DecisionTreeRegressor] = []

    def fit(self, X: NdArray, y: NdArray) -> GradientBoostingClassifier:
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

        if len(self.classes_) != 2:
            return self

        y_binary = [0.0] * n_samples
        for i in range(n_samples):
            y_binary[i] = 1.0 if float(y.data.flat[i]) == self.classes_[1] else 0.0

        pos_count = sum(y_binary)
        neg_count = float(n_samples) - pos_count
        if pos_count > 0 and neg_count > 0:
            import math
            self._initial_prediction = math.log(pos_count / neg_count)
        else:
            self._initial_prediction = 0.0

        current_pred = [self._initial_prediction] * n_samples

        self._trees = []
        for _ in range(self.n_estimators):
            residuals = [0.0] * n_samples
            for i in range(n_samples):
                p = self._sigmoid(current_pred[i])
                residuals[i] = y_binary[i] - p

            y_resid = array(residuals)
            tree = DecisionTreeRegressor(max_depth=self.max_depth)
            tree.fit(X, y_resid)
            self._trees.append(tree)

            pred_update = tree.predict(X)
            for i in range(n_samples):
                current_pred[i] += self.learning_rate * float(pred_update.data.flat[i])

        return self

    def _sigmoid(self, z: float) -> float:
        import math
        if z >= 0:
            ez = math.exp(-z)
            return 1.0 / (1.0 + ez)
        ez = math.exp(z)
        return ez / (1.0 + ez)

    def predict(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        result = [0.0] * n
        for i in range(n):
            score = self._initial_prediction
            for tree in self._trees:
                pred = tree.predict(X)
                score += self.learning_rate * float(pred.data.flat[i])
            p = self._sigmoid(score)
            result[i] = self.classes_[1] if p >= 0.5 else self.classes_[0]
        return array(result)


class GradientBoostingRegressor(RegressorMixin):
    def __init__(self, n_estimators: int = 10, learning_rate: float = 0.1, max_depth: int = 3) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.n_features_in_: int = 0
        self._initial_prediction: float = 0.0
        self._trees: list[DecisionTreeRegressor] = []

    def fit(self, X: NdArray, y: NdArray) -> GradientBoostingRegressor:
        n_samples = int(X.shape[0])
        self.n_features_in_ = int(X.shape[1])

        mean_y = 0.0
        for i in range(n_samples):
            mean_y += float(y.data.flat[i])
        mean_y /= float(n_samples)
        self._initial_prediction = mean_y

        current_pred = [mean_y] * n_samples

        self._trees = []
        for _ in range(self.n_estimators):
            residuals = [0.0] * n_samples
            for i in range(n_samples):
                residuals[i] = float(y.data.flat[i]) - current_pred[i]

            y_resid = array(residuals)
            tree = DecisionTreeRegressor(max_depth=self.max_depth)
            tree.fit(X, y_resid)
            self._trees.append(tree)

            pred_update = tree.predict(X)
            for i in range(n_samples):
                current_pred[i] += self.learning_rate * float(pred_update.data.flat[i])

        return self

    def predict(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        result = [0.0] * n
        for i in range(n):
            result[i] = self._initial_prediction
            for tree in self._trees:
                pred = tree.predict(X)
                result[i] += self.learning_rate * float(pred.data.flat[i])
        return array(result)
