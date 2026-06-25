import numpy as np
import pytest

from nidhogg.ndlib import NdArray, array
from nidhogg.sklearn.svm import LinearSVC, SVC


@pytest.fixture
def svm_data():
    np.random.seed(42)
    X = np.random.randn(200, 2).astype(np.float32)
    y = np.array([0.0] * 100 + [1.0] * 100, dtype=np.float32)
    X[:100, 0] += 2
    X[100:, 0] -= 2
    return NdArray.from_numpy(X), NdArray.from_numpy(y)


class TestSVC:
    def test_basic(self, svm_data):
        X, y = svm_data
        model = SVC(C=1.0, lr=0.01, n_iter=1000)
        model.fit(X, y)
        pred = model.predict(X)
        acc = 0.0
        for i in range(int(y.shape[0])):
            if float(pred.data.flat[i]) == float(y.data.flat[i]):
                acc += 1.0
        assert acc / float(y.shape[0]) > 0.85


class TestLinearSVC:
    def test_basic(self, svm_data):
        X, y = svm_data
        model = LinearSVC(C=1.0, lr=0.01, n_iter=1000)
        model.fit(X, y)
        pred = model.predict(X)
        acc = 0.0
        for i in range(int(y.shape[0])):
            if float(pred.data.flat[i]) == float(y.data.flat[i]):
                acc += 1.0
        assert acc / float(y.shape[0]) > 0.85

    def test_matches_sklearn(self, svm_data):
        from sklearn.svm import LinearSVC as SkLSVC

        X, y = svm_data
        model = LinearSVC(C=1.0, lr=0.01, n_iter=1000)
        model.fit(X, y)
        pred = model.predict(X)

        sk_model = SkLSVC(C=1.0, max_iter=1000, random_state=42)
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
