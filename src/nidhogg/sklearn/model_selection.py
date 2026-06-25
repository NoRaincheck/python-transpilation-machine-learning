from __future__ import annotations

import random as _random

from ..ndlib import NdArray, array
from .metrics import accuracy_score, mean_squared_error, r2_score


def train_test_split(
    X: NdArray, y: NdArray, test_size: float = 0.25, random_state: int | None = None
) -> tuple[NdArray, NdArray, NdArray, NdArray]:
    if random_state is not None:
        _random.seed(random_state)

    n = int(X.shape[0])
    n_cols = int(X.shape[1])
    n_test = int(n * test_size)
    n_train = n - n_test

    indices = list(range(n))
    _random.shuffle(indices)

    train_data = [0.0] * (n_train * n_cols)
    test_data = [0.0] * (n_test * n_cols)
    y_train_data = [0.0] * n_train
    y_test_data = [0.0] * n_test

    for i in range(n_train):
        idx = indices[i]
        for j in range(n_cols):
            train_data[i * n_cols + j] = float(X.data.flat[idx * n_cols + j])
        y_train_data[i] = float(y.data.flat[idx])

    for i in range(n_test):
        idx = indices[n_train + i]
        for j in range(n_cols):
            test_data[i * n_cols + j] = float(X.data.flat[idx * n_cols + j])
        y_test_data[i] = float(y.data.flat[idx])

    X_train = NdArray.from_numpy(__import__("numpy").array(train_data, dtype=__import__("numpy").float32).reshape((n_train, n_cols)))
    X_test = NdArray.from_numpy(__import__("numpy").array(test_data, dtype=__import__("numpy").float32).reshape((n_test, n_cols)))
    y_train = array(y_train_data)
    y_test = array(y_test_data)

    return X_train, X_test, y_train, y_test


class KFold:
    def __init__(self, n_splits: int = 5, shuffle: bool = False, random_state: int | None = None) -> None:
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X: NdArray) -> list[tuple[list[int], list[int]]]:
        n = int(X.shape[0])
        indices = list(range(n))
        if self.shuffle:
            if self.random_state is not None:
                _random.seed(self.random_state)
            _random.shuffle(indices)

        fold_sizes = [n // self.n_splits] * self.n_splits
        for i in range(n % self.n_splits):
            fold_sizes[i] += 1

        folds: list[list[int]] = []
        current = 0
        for fold_size in fold_sizes:
            folds.append(indices[current : current + fold_size])
            current += fold_size

        splits: list[tuple[list[int], list[int]]] = []
        for i in range(self.n_splits):
            test_indices = folds[i]
            train_indices = []
            for j in range(self.n_splits):
                if j != i:
                    train_indices.extend(folds[j])
            splits.append((train_indices, test_indices))

        return splits


def cross_val_score(
    estimator, X: NdArray, y: NdArray, cv: int = 5, scoring: str = "accuracy"
) -> NdArray:
    kf = KFold(n_splits=cv)
    splits = kf.split(X)
    scores = []

    n_cols = int(X.shape[1])
    for train_idx, test_idx in splits:
        n_train = len(train_idx)
        n_test = len(test_idx)

        X_train_data = [0.0] * (n_train * n_cols)
        y_train_data = [0.0] * n_train
        X_test_data = [0.0] * (n_test * n_cols)
        y_test_data = [0.0] * n_test

        for i, idx in enumerate(train_idx):
            for j in range(n_cols):
                X_train_data[i * n_cols + j] = float(X.data.flat[idx * n_cols + j])
            y_train_data[i] = float(y.data.flat[idx])

        for i, idx in enumerate(test_idx):
            for j in range(n_cols):
                X_test_data[i * n_cols + j] = float(X.data.flat[idx * n_cols + j])
            y_test_data[i] = float(y.data.flat[idx])

        X_train = NdArray.from_numpy(__import__("numpy").array(X_train_data, dtype=__import__("numpy").float32).reshape((n_train, n_cols)))
        X_test = NdArray.from_numpy(__import__("numpy").array(X_test_data, dtype=__import__("numpy").float32).reshape((n_test, n_cols)))
        y_train = array(y_train_data)
        y_test = array(y_test_data)

        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)

        if scoring == "accuracy":
            score = accuracy_score(y_test, y_pred)
        elif scoring == "neg_mean_squared_error":
            score = -mean_squared_error(y_test, y_pred)
        elif scoring == "r2":
            score = r2_score(y_test, y_pred)
        else:
            score = accuracy_score(y_test, y_pred)
        scores.append(score)

    return array(scores)
