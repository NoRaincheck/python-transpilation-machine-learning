import numpy as np
import pytest

from nidhogg.ndlib import NdArray, array
from nidhogg.sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor


@pytest.fixture
def knn_data():
    np.random.seed(42)
    X = np.random.randn(200, 2).astype(np.float32)
    y = np.array([0.0] * 100 + [1.0] * 100, dtype=np.float32)
    X[:100, 0] += 3
    X[100:, 0] -= 3
    return NdArray.from_numpy(X), NdArray.from_numpy(y)


class TestKNeighborsClassifier:
    def test_matches_sklearn(self, knn_data):
        from sklearn.neighbors import KNeighborsClassifier as SkKNN

        X, y = knn_data
        model = KNeighborsClassifier(n_neighbors=5)
        model.fit(X, y)
        pred = model.predict(X)

        sk_model = SkKNN(n_neighbors=5)
        sk_model.fit(X.data, y.data)
        sk_pred = sk_model.predict(X.data)

        np.testing.assert_array_equal(pred.data.flatten(), sk_pred.astype(np.float32))

    def test_accuracy(self, knn_data):
        X, y = knn_data
        model = KNeighborsClassifier(n_neighbors=3)
        model.fit(X, y)
        pred = model.predict(X)
        acc = 0.0
        for i in range(int(y.shape[0])):
            if float(pred.data.flat[i]) == float(y.data.flat[i]):
                acc += 1.0
        assert acc / float(y.shape[0]) > 0.9


class TestKNeighborsRegressor:
    def test_matches_sklearn(self):
        from sklearn.neighbors import KNeighborsRegressor as SkKNR

        np.random.seed(42)
        X = np.random.randn(100, 2).astype(np.float32)
        y = (X @ np.array([1.0, 2.0]) + 0.1 * np.random.randn(100)).astype(np.float32)
        X = NdArray.from_numpy(X)
        y = NdArray.from_numpy(y)

        model = KNeighborsRegressor(n_neighbors=5)
        model.fit(X, y)
        pred = model.predict(X)

        sk_model = SkKNR(n_neighbors=5)
        sk_model.fit(X.data, y.data)
        sk_pred = sk_model.predict(X.data)

        np.testing.assert_allclose(pred.data, sk_pred, rtol=1e-4, atol=1e-4)
