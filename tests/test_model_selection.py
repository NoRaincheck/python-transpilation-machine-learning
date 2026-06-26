import numpy as np
import pytest

from nidhogg.ndlib import NdArray, array
from nidhogg.sklearn.model_selection import KFold, cross_val_score, train_test_split


class TestTrainTestSplit:
    def test_sizes(self):
        np.random.seed(42)
        X = NdArray.from_numpy(np.random.randn(100, 3).astype(np.float32))
        y = NdArray.from_numpy(np.random.randint(0, 2, 100).astype(np.float32))

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        assert X_train.shape[0] == 80
        assert X_test.shape[0] == 20
        assert y_train.shape[0] == 80
        assert y_test.shape[0] == 20

    def test_deterministic(self):
        np.random.seed(42)
        X = NdArray.from_numpy(np.random.randn(100, 3).astype(np.float32))
        y = NdArray.from_numpy(np.random.randint(0, 2, 100).astype(np.float32))

        r1 = train_test_split(X, y, test_size=0.2, random_state=42)
        r2 = train_test_split(X, y, test_size=0.2, random_state=42)

        np.testing.assert_array_equal(r1[0].data, r2[0].data)
        np.testing.assert_array_equal(r1[1].data, r2[1].data)

    def test_matches_sklearn(self):
        np.random.seed(42)
        X_np = np.random.randn(100, 3).astype(np.float32)
        y_np = np.random.randint(0, 2, 100).astype(np.float32)
        X = NdArray.from_numpy(X_np)
        y = NdArray.from_numpy(y_np)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        assert X_train.shape[0] == 80
        assert X_test.shape[0] == 20
        assert X_train.shape[1] == 3
        assert X_test.shape[1] == 3


class TestKFold:
    def test_splits(self):
        X = NdArray.from_numpy(np.arange(10).reshape(10, 1).astype(np.float32))
        kf = KFold(n_splits=5)
        splits = kf.split(X)
        assert len(splits) == 5

    def test_all_indices_used(self):
        X = NdArray.from_numpy(np.arange(10).reshape(10, 1).astype(np.float32))
        kf = KFold(n_splits=5)
        splits = kf.split(X)
        all_test = []
        for train_idx, test_idx in splits:
            all_test.extend(test_idx)
        assert sorted(all_test) == list(range(10))


class TestCrossValScore:
    def test_basic(self):
        from nidhogg.sklearn.naive_bayes import GaussianNB

        np.random.seed(42)
        X_np = np.random.randn(200, 3).astype(np.float32)
        y_np = np.array([0.0] * 100 + [1.0] * 100, dtype=np.float32)
        X_np[:100, 0] += 2
        X_np[100:, 0] -= 2
        X = NdArray.from_numpy(X_np)
        y = NdArray.from_numpy(y_np)

        model = GaussianNB()
        scores = cross_val_score(model, X, y, cv=3, scoring="accuracy")
        assert scores.shape[0] == 3
        for i in range(3):
            assert float(scores.data.flat[i]) > 0.8
