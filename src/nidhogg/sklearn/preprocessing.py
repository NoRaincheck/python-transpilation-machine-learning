from __future__ import annotations

import numpy as np

from ..ndlib import NdArray, array
from .base import BaseEstimator


class StandardScaler(BaseEstimator):
    def __init__(self) -> None:
        self.scale_: NdArray | None = None
        self.mean_: NdArray | None = None
        self.var_: NdArray | None = None
        self.n_features_in_: int = 0

    def fit(self, X: NdArray, y: NdArray | None = None) -> StandardScaler:
        self.n_features_in_ = int(X.shape[1])
        self.mean_ = array(np.mean(X.data, axis=0).tolist())
        self.var_ = array(np.var(X.data, axis=0).tolist())
        scale_data = np.sqrt(self.var_.data).tolist()
        for i in range(len(scale_data)):
            if scale_data[i] == 0.0:
                scale_data[i] = 1.0
        self.scale_ = array(scale_data)
        return self

    def transform(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        mean_row = _broadcast_row(self.mean_, n, self.n_features_in_)
        scale_row = _broadcast_row(self.scale_, n, self.n_features_in_)
        result_data = np.subtract(X.data, mean_row.data)
        result_data = np.divide(result_data, scale_row.data)
        return NdArray.from_numpy(result_data.astype(np.float32))

    def fit_transform(self, X: NdArray, y: NdArray | None = None) -> NdArray:
        self.fit(X, y)
        return self.transform(X)


class MinMaxScaler(BaseEstimator):
    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        self.feature_range = feature_range
        self.scale_: NdArray | None = None
        self.min_: NdArray | None = None
        self.data_min_: NdArray | None = None
        self.data_max_: NdArray | None = None
        self.n_features_in_: int = 0

    def fit(self, X: NdArray, y: NdArray | None = None) -> MinMaxScaler:
        self.n_features_in_ = int(X.shape[1])
        self.data_min_ = array(np.min(X.data, axis=0).tolist())
        self.data_max_ = array(np.max(X.data, axis=0).tolist())
        data_range = np.subtract(self.data_max_.data, self.data_min_.data)
        for i in range(len(data_range)):
            if data_range[i] == 0.0:
                data_range[i] = 1.0
        diff = self.feature_range[1] - self.feature_range[0]
        scale_data = (diff / data_range).tolist()
        self.scale_ = array(scale_data)
        self.min_ = array([self.feature_range[0]] * self.n_features_in_)
        return self

    def transform(self, X: NdArray) -> NdArray:
        n = int(X.shape[0])
        min_row = _broadcast_row(self.data_min_, n, self.n_features_in_)
        scale_row = _broadcast_row(self.scale_, n, self.n_features_in_)
        offset_row = _broadcast_row(self.min_, n, self.n_features_in_)
        result_data = np.subtract(X.data, min_row.data)
        result_data = np.multiply(result_data, scale_row.data)
        result_data = np.add(result_data, offset_row.data)
        return NdArray.from_numpy(result_data.astype(np.float32))

    def fit_transform(self, X: NdArray, y: NdArray | None = None) -> NdArray:
        self.fit(X, y)
        return self.transform(X)


class LabelEncoder(BaseEstimator):
    def __init__(self) -> None:
        self.classes_: list[float] = []
        self.n_classes_: int = 0

    def fit(self, y: NdArray) -> LabelEncoder:
        seen: list[float] = []
        for i in range(int(y.shape[0])):
            val = float(y.data.flat[i])
            found = False
            for s in seen:
                if s == val:
                    found = True
                    break
            if not found:
                seen.append(val)
        self.classes_ = seen
        self.n_classes_ = len(seen)
        return self

    def transform(self, y: NdArray) -> NdArray:
        n = int(y.shape[0])
        result_data = []
        for i in range(n):
            val = float(y.data.flat[i])
            idx = 0.0
            for j in range(self.n_classes_):
                if self.classes_[j] == val:
                    idx = float(j)
                    break
            result_data.append(idx)
        return array(result_data)

    def fit_transform(self, y: NdArray) -> NdArray:
        self.fit(y)
        return self.transform(y)

    def inverse_transform(self, y: NdArray) -> NdArray:
        n = int(y.shape[0])
        result_data = []
        for i in range(n):
            idx = int(y.data.flat[i])
            if 0 <= idx < self.n_classes_:
                result_data.append(self.classes_[idx])
            else:
                result_data.append(0.0)
        return array(result_data)


class OneHotEncoder(BaseEstimator):
    def __init__(self) -> None:
        self.n_features_in_: int = 0
        self.n_values_: list[int] = []
        self.categories_: list[list[float]] = []

    def fit(self, X: NdArray, y: NdArray | None = None) -> OneHotEncoder:
        n_samples = int(X.shape[0])
        self.n_features_in_ = int(X.shape[1])
        self.n_values_ = []
        self.categories_ = []
        for col in range(self.n_features_in_):
            seen: list[float] = []
            for row in range(n_samples):
                val = float(X.data.flat[row * self.n_features_in_ + col])
                found = False
                for s in seen:
                    if s == val:
                        found = True
                        break
                if not found:
                    seen.append(val)
            self.categories_.append(seen)
            self.n_values_.append(len(seen))
        return self

    def transform(self, X: NdArray) -> NdArray:
        n_samples = int(X.shape[0])
        total_cols = 0
        for v in self.n_values_:
            total_cols += v
        result_data = np.zeros((n_samples, total_cols), dtype=np.float32)
        col_offset = 0
        for col in range(self.n_features_in_):
            for row in range(n_samples):
                val = float(X.data.flat[row * self.n_features_in_ + col])
                for k in range(len(self.categories_[col])):
                    if self.categories_[col][k] == val:
                        result_data[row, col_offset + k] = 1.0
                        break
            col_offset += self.n_values_[col]
        return NdArray.from_numpy(result_data)

    def fit_transform(self, X: NdArray, y: NdArray | None = None) -> NdArray:
        self.fit(X, y)
        return self.transform(X)


def _broadcast_row(vec: NdArray, n_rows: int, n_cols: int) -> NdArray:
    flat = np.tile(vec.data, n_rows).reshape((n_rows, n_cols))
    return NdArray.from_numpy(flat.astype(np.float32))
