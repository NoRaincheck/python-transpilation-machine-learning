import numpy as np
import pytest

from nidhogg.ndlib import NdArray, array
from nidhogg.sklearn.naive_bayes import GaussianNB


@pytest.fixture
def nb_data():
    np.random.seed(42)
    X = np.random.randn(200, 2).astype(np.float32)
    y = np.array([0.0] * 100 + [1.0] * 100, dtype=np.float32)
    X[:100, 0] += 2
    X[100:, 0] -= 2
    return NdArray.from_numpy(X), NdArray.from_numpy(y)


class TestGaussianNB:
    def test_matches_sklearn(self, nb_data):
        from sklearn.naive_bayes import GaussianNB as SkGNB

        X, y = nb_data
        model = GaussianNB()
        model.fit(X, y)
        pred = model.predict(X)

        sk_model = SkGNB()
        sk_model.fit(X.data, y.data)
        sk_pred = sk_model.predict(X.data)

        np.testing.assert_array_equal(pred.data.flatten(), sk_pred.astype(np.float32))

    def test_predict_proba(self, nb_data):
        X, y = nb_data
        model = GaussianNB()
        model.fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape[0] == 200
        assert proba.shape[1] == 2
        for i in range(200):
            p0 = float(proba.data.flat[i * 2])
            p1 = float(proba.data.flat[i * 2 + 1])
            assert abs(p0 + p1 - 1.0) < 1e-5

    def test_multiclass(self):
        np.random.seed(42)
        X = np.random.randn(300, 2).astype(np.float32)
        y = np.zeros(300, dtype=np.float32)
        X[:100, 0] += 3
        X[100:200, 0] -= 3
        X[200:, 1] += 3
        y[100:200] = 1.0
        y[200:] = 2.0
        X = NdArray.from_numpy(X)
        y = NdArray.from_numpy(y)

        model = GaussianNB()
        model.fit(X, y)
        pred = model.predict(X)
        acc = 0.0
        for i in range(300):
            if float(pred.data.flat[i]) == float(y.data.flat[i]):
                acc += 1.0
        assert acc / 300.0 > 0.85
