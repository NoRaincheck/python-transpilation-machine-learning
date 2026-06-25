import numpy as np
import pytest

from nidhogg.ndlib import NdArray, array
from nidhogg.sklearn.linear_model import (
    LinearRegression,
    LogisticRegression,
    Perceptron,
    Ridge,
    SGDClassifier,
)


@pytest.fixture
def linear_data():
    np.random.seed(42)
    X = np.random.randn(100, 3).astype(np.float32)
    y = (X @ np.array([1.0, 2.0, 3.0]) + 0.1 * np.random.randn(100).astype(np.float32))
    return NdArray.from_numpy(X), NdArray.from_numpy(y.astype(np.float32))


@pytest.fixture
def binary_data():
    np.random.seed(42)
    X = np.random.randn(200, 2).astype(np.float32)
    y = np.array([0.0] * 100 + [1.0] * 100, dtype=np.float32)
    mask0 = y == 0
    mask1 = y == 1
    X[mask0, 0] -= 2
    X[mask1, 0] += 2
    return NdArray.from_numpy(X), NdArray.from_numpy(y)


@pytest.fixture
def multiclass_data():
    np.random.seed(42)
    X = np.random.randn(300, 2).astype(np.float32)
    y = np.zeros(300, dtype=np.float32)
    X[:100, 0] += 3
    X[100:200, 0] -= 3
    X[200:, 1] += 3
    y[100:200] = 1.0
    y[200:] = 2.0
    return NdArray.from_numpy(X), NdArray.from_numpy(y)


class TestLinearRegression:
    def test_perfect_linear(self):
        X = NdArray.from_numpy(np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32))
        y = NdArray.from_numpy(np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32))
        model = LinearRegression(lr=0.01, n_iter=2000)
        model.fit(X, y)
        pred = model.predict(X)
        np.testing.assert_allclose(pred.data, y.data, atol=0.1)

    def test_matches_sklearn(self, linear_data):
        X, y = linear_data
        model = LinearRegression(lr=0.01, n_iter=2000)
        model.fit(X, y)
        pred = model.predict(X)

        from sklearn.linear_model import LinearRegression as SkLR
        sk_model = SkLR()
        sk_model.fit(X.data, y.data)
        sk_pred = sk_model.predict(X.data)

        np.testing.assert_allclose(pred.data, sk_pred, rtol=0.1, atol=0.1)


class TestRidge:
    def test_ridge_reduces_coef(self, linear_data):
        X, y = linear_data
        lr_model = LinearRegression(lr=0.01, n_iter=2000)
        lr_model.fit(X, y)
        ridge_model = Ridge(alpha=100.0, lr=0.01, n_iter=5000)
        ridge_model.fit(X, y)
        lr_norm = sum(float(lr_model.coef_.data.flat[j]) ** 2 for j in range(3)) ** 0.5
        ridge_norm = sum(float(ridge_model.coef_.data.flat[j]) ** 2 for j in range(3)) ** 0.5
        assert ridge_norm < lr_norm

    def test_predict_shape(self, linear_data):
        X, y = linear_data
        model = Ridge(alpha=1.0, lr=0.01, n_iter=1000)
        model.fit(X, y)
        pred = model.predict(X)
        assert pred.shape[0] == 100


class TestLogisticRegression:
    def test_binary(self, binary_data):
        X, y = binary_data
        model = LogisticRegression(lr=0.1, n_iter=100)
        model.fit(X, y)
        pred = model.predict(X)
        acc = 0.0
        for i in range(int(y.shape[0])):
            if float(pred.data.flat[i]) == float(y.data.flat[i]):
                acc += 1.0
        assert acc / float(y.shape[0]) > 0.9

    def test_multiclass(self, multiclass_data):
        X, y = multiclass_data
        model = LogisticRegression(lr=0.1, n_iter=100)
        model.fit(X, y)
        pred = model.predict(X)
        acc = 0.0
        for i in range(int(y.shape[0])):
            if float(pred.data.flat[i]) == float(y.data.flat[i]):
                acc += 1.0
        assert acc / float(y.shape[0]) > 0.8


class TestSGDClassifier:
    def test_binary(self, binary_data):
        X, y = binary_data
        model = SGDClassifier(lr=0.01, n_iter=100)
        model.fit(X, y)
        pred = model.predict(X)
        acc = 0.0
        for i in range(int(y.shape[0])):
            if float(pred.data.flat[i]) == float(y.data.flat[i]):
                acc += 1.0
        assert acc / float(y.shape[0]) > 0.85


class TestPerceptron:
    def test_binary(self, binary_data):
        X, y = binary_data
        model = Perceptron(lr=1.0, n_iter=10)
        model.fit(X, y)
        pred = model.predict(X)
        acc = 0.0
        for i in range(int(y.shape[0])):
            if float(pred.data.flat[i]) == float(y.data.flat[i]):
                acc += 1.0
        assert acc / float(y.shape[0]) > 0.85
