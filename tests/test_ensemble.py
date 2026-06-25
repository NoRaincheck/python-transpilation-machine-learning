import numpy as np
import pytest

from nidhogg.ndlib import NdArray, array
from nidhogg.sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)


@pytest.fixture
def ensemble_data():
    np.random.seed(42)
    X = np.random.randn(200, 2).astype(np.float32)
    y = np.array([0.0] * 100 + [1.0] * 100, dtype=np.float32)
    X[:100, 0] += 2
    X[100:, 0] -= 2
    return NdArray.from_numpy(X), NdArray.from_numpy(y)


class TestRandomForestClassifier:
    def test_basic(self, ensemble_data):
        X, y = ensemble_data
        model = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)
        model.fit(X, y)
        pred = model.predict(X)
        acc = 0.0
        for i in range(int(y.shape[0])):
            if float(pred.data.flat[i]) == float(y.data.flat[i]):
                acc += 1.0
        assert acc / float(y.shape[0]) > 0.9

    def test_matches_sklearn(self, ensemble_data):
        from sklearn.ensemble import RandomForestClassifier as SkRFC

        X, y = ensemble_data
        model = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)
        model.fit(X, y)
        pred = model.predict(X)

        sk_model = SkRFC(n_estimators=10, max_depth=5, random_state=42)
        sk_model.fit(X.data, y.data)
        sk_pred = sk_model.predict(X.data).astype(np.float32)

        our_acc = sum(
            1.0 for i in range(int(y.shape[0]))
            if float(pred.data.flat[i]) == float(y.data.flat[i])
        ) / float(y.shape[0])
        sk_acc = sum(
            1.0 for i in range(int(y.shape[0]))
            if sk_pred[i] == float(y.data.flat[i])
        ) / float(y.shape[0])

        assert abs(our_acc - sk_acc) < 0.15


class TestRandomForestRegressor:
    def test_basic(self):
        np.random.seed(42)
        X = np.random.randn(100, 2).astype(np.float32)
        y = (X @ np.array([1.0, 2.0]) + 0.1 * np.random.randn(100).astype(np.float32))
        X = NdArray.from_numpy(X)
        y = NdArray.from_numpy(y)

        model = RandomForestRegressor(n_estimators=10, max_depth=5, random_state=42)
        model.fit(X, y)
        pred = model.predict(X)
        assert pred.shape[0] == 100
        mse = sum(
            (float(pred.data.flat[i]) - float(y.data.flat[i])) ** 2
            for i in range(100)
        ) / 100.0
        assert mse < 2.0


class TestGradientBoostingClassifier:
    def test_basic(self, ensemble_data):
        X, y = ensemble_data
        model = GradientBoostingClassifier(n_estimators=10, learning_rate=0.1, max_depth=3)
        model.fit(X, y)
        pred = model.predict(X)
        acc = 0.0
        for i in range(int(y.shape[0])):
            if float(pred.data.flat[i]) == float(y.data.flat[i]):
                acc += 1.0
        assert acc / float(y.shape[0]) > 0.85


class TestGradientBoostingRegressor:
    def test_basic(self):
        np.random.seed(42)
        X = np.random.randn(100, 2).astype(np.float32)
        y = (X @ np.array([1.0, 2.0]) + 0.1 * np.random.randn(100).astype(np.float32))
        X = NdArray.from_numpy(X)
        y = NdArray.from_numpy(y)

        model = GradientBoostingRegressor(n_estimators=20, learning_rate=0.1, max_depth=3)
        model.fit(X, y)
        pred = model.predict(X)
        assert pred.shape[0] == 100
        mse = sum(
            (float(pred.data.flat[i]) - float(y.data.flat[i])) ** 2
            for i in range(100)
        ) / 100.0
        assert mse < 3.0
