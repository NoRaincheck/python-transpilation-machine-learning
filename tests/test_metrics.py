import numpy as np
import pytest

from nidhogg.ndlib import NdArray, array
from nidhogg.sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


class TestAccuracyScore:
    def test_perfect(self):
        y_true = array([0.0, 1.0, 2.0, 0.0, 1.0])
        y_pred = array([0.0, 1.0, 2.0, 0.0, 1.0])
        assert accuracy_score(y_true, y_pred) == pytest.approx(1.0)

    def test_zero(self):
        y_true = array([0.0, 1.0, 2.0])
        y_pred = array([1.0, 2.0, 0.0])
        assert accuracy_score(y_true, y_pred) == pytest.approx(0.0)

    def test_matches_sklearn(self):
        from sklearn.metrics import accuracy_score as sk_accuracy

        np.random.seed(42)
        y_true_np = np.random.randint(0, 3, 100).astype(np.float32)
        y_pred_np = np.random.randint(0, 3, 100).astype(np.float32)
        y_true = NdArray.from_numpy(y_true_np)
        y_pred = NdArray.from_numpy(y_pred_np)

        assert accuracy_score(y_true, y_pred) == pytest.approx(sk_accuracy(y_true_np, y_pred_np))


class TestMSE:
    def test_perfect(self):
        y_true = array([1.0, 2.0, 3.0])
        y_pred = array([1.0, 2.0, 3.0])
        assert mean_squared_error(y_true, y_pred) == pytest.approx(0.0)

    def test_matches_sklearn(self):
        from sklearn.metrics import mean_squared_error as sk_mse

        np.random.seed(42)
        y_true_np = np.random.randn(100).astype(np.float32)
        y_pred_np = y_true_np + 0.1 * np.random.randn(100).astype(np.float32)
        y_true = NdArray.from_numpy(y_true_np)
        y_pred = NdArray.from_numpy(y_pred_np)

        assert mean_squared_error(y_true, y_pred) == pytest.approx(
            sk_mse(y_true_np, y_pred_np), rel=1e-4
        )


class TestMAE:
    def test_perfect(self):
        y_true = array([1.0, 2.0, 3.0])
        y_pred = array([1.0, 2.0, 3.0])
        assert mean_absolute_error(y_true, y_pred) == pytest.approx(0.0)

    def test_matches_sklearn(self):
        from sklearn.metrics import mean_absolute_error as sk_mae

        np.random.seed(42)
        y_true_np = np.random.randn(100).astype(np.float32)
        y_pred_np = y_true_np + 0.1 * np.random.randn(100).astype(np.float32)
        y_true = NdArray.from_numpy(y_true_np)
        y_pred = NdArray.from_numpy(y_pred_np)

        assert mean_absolute_error(y_true, y_pred) == pytest.approx(
            sk_mae(y_true_np, y_pred_np), rel=1e-4
        )


class TestR2Score:
    def test_perfect(self):
        y_true = array([1.0, 2.0, 3.0, 4.0])
        y_pred = array([1.0, 2.0, 3.0, 4.0])
        assert r2_score(y_true, y_pred) == pytest.approx(1.0)

    def test_matches_sklearn(self):
        from sklearn.metrics import r2_score as sk_r2

        np.random.seed(42)
        y_true_np = np.random.randn(100).astype(np.float32)
        y_pred_np = y_true_np + 0.1 * np.random.randn(100).astype(np.float32)
        y_true = NdArray.from_numpy(y_true_np)
        y_pred = NdArray.from_numpy(y_pred_np)

        assert r2_score(y_true, y_pred) == pytest.approx(sk_r2(y_true_np, y_pred_np), rel=1e-4)


class TestConfusionMatrix:
    def test_perfect(self):
        y_true = array([0.0, 1.0, 2.0, 0.0, 1.0])
        y_pred = array([0.0, 1.0, 2.0, 0.0, 1.0])
        cm = confusion_matrix(y_true, y_pred)
        expected = np.array([[2, 0, 0], [0, 2, 0], [0, 0, 1]], dtype=np.float32)
        np.testing.assert_array_equal(cm.data, expected)

    def test_matches_sklearn(self):
        from sklearn.metrics import confusion_matrix as sk_cm

        y_true_np = np.array([0, 0, 1, 1, 2, 2], dtype=np.float32)
        y_pred_np = np.array([0, 1, 1, 1, 2, 0], dtype=np.float32)
        y_true = NdArray.from_numpy(y_true_np)
        y_pred = NdArray.from_numpy(y_pred_np)

        cm = confusion_matrix(y_true, y_pred)
        sk_cm_result = sk_cm(y_true_np, y_pred_np)
        np.testing.assert_array_equal(cm.data, sk_cm_result.astype(np.float32))


class TestLogLoss:
    def test_perfect(self):
        y_true = array([1.0, 0.0, 1.0])
        y_pred = array([0.9, 0.1, 0.8])
        loss = log_loss(y_true, y_pred)
        assert loss < 0.2

    def test_matches_sklearn(self):
        from sklearn.metrics import log_loss as sk_log_loss

        np.random.seed(42)
        y_true_np = np.array([1, 0, 1, 1, 0], dtype=np.float32)
        y_pred_np = np.array([0.9, 0.2, 0.8, 0.7, 0.3], dtype=np.float32)
        y_true = NdArray.from_numpy(y_true_np)
        y_pred = NdArray.from_numpy(y_pred_np)

        assert log_loss(y_true, y_pred) == pytest.approx(
            sk_log_loss(y_true_np, y_pred_np), rel=1e-3
        )
