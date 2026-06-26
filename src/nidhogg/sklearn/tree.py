from __future__ import annotations

from ..ndlib import NdArray, array
from .base import ClassifierMixin, RegressorMixin


class DecisionTreeClassifier(ClassifierMixin):
    def __init__(self, max_depth: int = 10) -> None:
        self.max_depth = max_depth
        self.n_features_in_: int = 0
        self.classes_: list[float] = []
        self._tree: _TreeNode | None = None

    def fit(self, X: NdArray, y: NdArray) -> DecisionTreeClassifier:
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
        self._tree = _build_tree(X, y, n_samples, self.n_features_in_, self.max_depth, self.classes_)
        return self

    def predict(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        result = [0.0] * n
        for i in range(n):
            x: list[float] = []
            for j in range(self.n_features_in_):
                x.append(float(X.data.flat[i * self.n_features_in_ + j]))
            result[i] = _predict_single(x, self._tree)
        return array(result)


class DecisionTreeRegressor(RegressorMixin):
    def __init__(self, max_depth: int = 10) -> None:
        self.max_depth = max_depth
        self.n_features_in_: int = 0
        self._tree: _TreeNode | None = None

    def fit(self, X: NdArray, y: NdArray) -> DecisionTreeRegressor:
        n_samples = int(X.shape[0])
        self.n_features_in_ = int(X.shape[1])
        self._tree = _build_tree_regr(X, y, n_samples, self.n_features_in_, self.max_depth)
        return self

    def predict(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        result = [0.0] * n
        for i in range(n):
            x: list[float] = []
            for j in range(self.n_features_in_):
                x.append(float(X.data.flat[i * self.n_features_in_ + j]))
            result[i] = _predict_single_regr(x, self._tree)
        return array(result)


class _TreeNode:
    def __init__(self) -> None:
        self.feature: int = 0
        self.threshold: float = 0.0
        self.left: _TreeNode | None = None
        self.right: _TreeNode | None = None
        self.value: float = 0.0
        self.is_leaf: bool = False


def _gini(labels: list[float], classes: list[float]) -> float:
    n = float(len(labels))
    if n == 0:
        return 0.0
    impurity: float = 1.0
    for c in classes:
        count: float = 0.0
        for lbl in labels:
            if lbl == c:
                count += 1.0
        p = count / n
        impurity -= p * p
    return impurity


def _best_split(X: NdArray, y: NdArray, n_samples: int, n_features: int, classes: list[float]) -> tuple[int, float, float]:
    best_feature: int = 0
    best_threshold: float = 0.0
    best_gini: float = 3.4028235e+38

    for j in range(n_features):
        values: list[float] = []
        for i in range(n_samples):
            values.append(float(X.data.flat[i * n_features + j]))
        unique_vals: list[float] = []
        for v in values:
            found = False
            for u in unique_vals:
                diff = u - v
                if diff < 0:
                    diff = -diff
                if diff < 1e-10:
                    found = True
                    break
            if not found:
                unique_vals.append(v)
        for k in range(len(unique_vals) - 1):
            threshold = (unique_vals[k] + unique_vals[k + 1]) / 2.0
            left_labels: list[float] = []
            right_labels: list[float] = []
            for i in range(n_samples):
                if float(X.data.flat[i * n_features + j]) <= threshold:
                    left_labels.append(float(y.data.flat[i]))
                else:
                    right_labels.append(float(y.data.flat[i]))
            if len(left_labels) == 0 or len(right_labels) == 0:
                continue
            left_gini = _gini(left_labels, classes)
            right_gini = _gini(right_labels, classes)
            weighted = (float(len(left_labels)) * left_gini + float(len(right_labels)) * right_gini) / float(n_samples)
            if weighted < best_gini:
                best_gini = weighted
                best_feature = j
                best_threshold = threshold

    return best_feature, best_threshold, best_gini


def _build_tree(X: NdArray, y: NdArray, n_samples: int, n_features: int, max_depth: int, classes: list[float]) -> _TreeNode:
    node = _TreeNode()

    labels: list[float] = []
    for i in range(n_samples):
        labels.append(float(y.data.flat[i]))
    majority = _majority_label(labels, classes)
    node.value = majority

    if max_depth <= 0 or n_samples < 2:
        node.is_leaf = True
        return node

    pure = True
    for i in range(1, n_samples):
        if labels[i] != labels[0]:
            pure = False
            break
    if pure:
        node.is_leaf = True
        return node

    feature, threshold, gini = _best_split(X, y, n_samples, n_features, classes)
    if gini >= _gini(labels, classes):
        node.is_leaf = True
        return node

    node.feature = feature
    node.threshold = threshold

    left_idx: list[int] = []
    right_idx: list[int] = []
    for i in range(n_samples):
        if float(X.data.flat[i * n_features + feature]) <= threshold:
            left_idx.append(i)
        else:
            right_idx.append(i)

    if len(left_idx) == 0 or len(right_idx) == 0:
        node.is_leaf = True
        return node

    X_left_data: list[float] = [0.0] * (len(left_idx) * n_features)
    y_left_data: list[float] = [0.0] * len(left_idx)
    for i in range(len(left_idx)):
        idx: int = left_idx[i]
        for j in range(n_features):
            X_left_data[i * n_features + j] = float(X.data.flat[idx * n_features + j])
        y_left_data[i] = float(y.data.flat[idx])

    X_right_data: list[float] = [0.0] * (len(right_idx) * n_features)
    y_right_data: list[float] = [0.0] * len(right_idx)
    for i in range(len(right_idx)):
        idx: int = right_idx[i]
        for j in range(n_features):
            X_right_data[i * n_features + j] = float(X.data.flat[idx * n_features + j])
        y_right_data[i] = float(y.data.flat[idx])

    X_left = _make_ndarray(X_left_data, len(left_idx), n_features)
    y_left = array(y_left_data)
    X_right = _make_ndarray(X_right_data, len(right_idx), n_features)
    y_right = array(y_right_data)

    node.left = _build_tree(X_left, y_left, len(left_idx), n_features, max_depth - 1, classes)
    node.right = _build_tree(X_right, y_right, len(right_idx), n_features, max_depth - 1, classes)
    return node


def _make_ndarray(data: list[float], rows: int, cols: int) -> NdArray:
    result = array(data)
    result.shape = [float(rows), float(cols)]
    return result


def _majority_label(labels: list[float], classes: list[float]) -> float:
    counts: list[float] = [0.0] * len(classes)
    for lbl in labels:
        for idx in range(len(classes)):
            if lbl == classes[idx]:
                counts[idx] += 1.0
                break
    best_label: float = classes[0]
    best_count: float = 0.0
    for idx in range(len(classes)):
        if counts[idx] > best_count:
            best_count = counts[idx]
            best_label = classes[idx]
    return best_label


def _predict_single(x: list[float], node: _TreeNode | None) -> float:
    if node is None:
        return 0.0
    if node.is_leaf:
        return node.value
    if x[node.feature] <= node.threshold:
        return _predict_single(x, node.left)
    else:
        return _predict_single(x, node.right)


def _build_tree_regr(X: NdArray, y: NdArray, n_samples: int, n_features: int, max_depth: int) -> _TreeNode:
    node = _TreeNode()
    mean_val: float = 0.0
    for i in range(n_samples):
        mean_val += float(y.data.flat[i])
    mean_val /= float(n_samples)
    node.value = mean_val

    if max_depth <= 0 or n_samples < 2:
        node.is_leaf = True
        return node

    best_feature: int = 0
    best_threshold: float = 0.0
    best_mse: float = 3.4028235e+38
    total_var: float = 0.0
    for i in range(n_samples):
        d = float(y.data.flat[i]) - mean_val
        total_var += d * d
    total_var /= float(n_samples)

    for j in range(n_features):
        values: list[float] = []
        for i in range(n_samples):
            values.append(float(X.data.flat[i * n_features + j]))
        unique_vals: list[float] = []
        for v in values:
            found = False
            for u in unique_vals:
                diff = u - v
                if diff < 0:
                    diff = -diff
                if diff < 1e-10:
                    found = True
                    break
            if not found:
                unique_vals.append(v)
        for k in range(len(unique_vals) - 1):
            threshold = (unique_vals[k] + unique_vals[k + 1]) / 2.0
            left_y: list[float] = []
            right_y: list[float] = []
            for i in range(n_samples):
                if float(X.data.flat[i * n_features + j]) <= threshold:
                    left_y.append(float(y.data.flat[i]))
                else:
                    right_y.append(float(y.data.flat[i]))
            if len(left_y) == 0 or len(right_y) == 0:
                continue
            left_mse = _mse(left_y)
            right_mse = _mse(right_y)
            weighted = (float(len(left_y)) * left_mse + float(len(right_y)) * right_mse) / float(n_samples)
            if weighted < best_mse:
                best_mse = weighted
                best_feature = j
                best_threshold = threshold

    if best_mse >= total_var:
        node.is_leaf = True
        return node

    node.feature = best_feature
    node.threshold = best_threshold

    left_idx: list[int] = []
    right_idx: list[int] = []
    for i in range(n_samples):
        if float(X.data.flat[i * n_features + best_feature]) <= best_threshold:
            left_idx.append(i)
        else:
            right_idx.append(i)

    if len(left_idx) == 0 or len(right_idx) == 0:
        node.is_leaf = True
        return node

    X_left_data: list[float] = [0.0] * (len(left_idx) * n_features)
    y_left_data: list[float] = [0.0] * len(left_idx)
    for i in range(len(left_idx)):
        idx: int = left_idx[i]
        for j in range(n_features):
            X_left_data[i * n_features + j] = float(X.data.flat[idx * n_features + j])
        y_left_data[i] = float(y.data.flat[idx])

    X_right_data: list[float] = [0.0] * (len(right_idx) * n_features)
    y_right_data: list[float] = [0.0] * len(right_idx)
    for i in range(len(right_idx)):
        idx: int = right_idx[i]
        for j in range(n_features):
            X_right_data[i * n_features + j] = float(X.data.flat[idx * n_features + j])
        y_right_data[i] = float(y.data.flat[idx])

    X_left = _make_ndarray(X_left_data, len(left_idx), n_features)
    y_left = array(y_left_data)
    X_right = _make_ndarray(X_right_data, len(right_idx), n_features)
    y_right = array(y_right_data)

    node.left = _build_tree_regr(X_left, y_left, len(left_idx), n_features, max_depth - 1)
    node.right = _build_tree_regr(X_right, y_right, len(right_idx), n_features, max_depth - 1)
    return node


def _mse(values: list[float]) -> float:
    n = float(len(values))
    if n == 0:
        return 0.0
    total_sum: float = 0.0
    for v in values:
        total_sum += v
    mean = total_sum / n
    total: float = 0.0
    for v in values:
        d = v - mean
        total += d * d
    return total / n


def _predict_single_regr(x: list[float], node: _TreeNode | None) -> float:
    if node is None:
        return 0.0
    if node.is_leaf:
        return node.value
    if x[node.feature] <= node.threshold:
        return _predict_single_regr(x, node.left)
    else:
        return _predict_single_regr(x, node.right)
