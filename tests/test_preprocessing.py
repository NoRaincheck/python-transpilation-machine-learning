import numpy as np
import pytest

from nidhogg.ndlib import NdArray, array
from nidhogg.sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    StandardScaler,
)


@pytest.fixture
def simple_data():
    np.random.seed(42)
    X = np.random.randn(100, 3).astype(np.float32)
    return NdArray.from_numpy(X)


@pytest.fixture
def simple_data_np():
    np.random.seed(42)
    return np.random.randn(100, 3).astype(np.float32)


@pytest.fixture
def labeled_data():
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2], dtype=np.float32)
    return NdArray.from_numpy(y)


@pytest.fixture
def labeled_data_np():
    return np.array([0, 1, 2, 0, 1, 2, 0, 1, 2], dtype=np.float32)


class TestStandardScaler:
    def test_fit_transform(self, simple_data, simple_data_np):
        from sklearn.preprocessing import StandardScaler as SkScaler

        scaler = StandardScaler()
        result = scaler.fit_transform(simple_data)

        sk_scaler = SkScaler()
        sk_result = sk_scaler.fit_transform(simple_data_np)

        np.testing.assert_allclose(result.data, sk_result, rtol=1e-4, atol=1e-4)

    def test_transform(self, simple_data, simple_data_np):
        from sklearn.preprocessing import StandardScaler as SkScaler

        scaler = StandardScaler()
        scaler.fit(simple_data)
        result = scaler.transform(simple_data)

        sk_scaler = SkScaler()
        sk_scaler.fit(simple_data_np)
        sk_result = sk_scaler.transform(simple_data_np)

        np.testing.assert_allclose(result.data, sk_result, rtol=1e-4, atol=1e-4)

    def test_mean_zero(self, simple_data):
        scaler = StandardScaler()
        result = scaler.fit_transform(simple_data)
        col_means = np.mean(result.data, axis=0)
        np.testing.assert_allclose(col_means, 0.0, atol=1e-6)

    def test_std_one(self, simple_data):
        scaler = StandardScaler()
        result = scaler.fit_transform(simple_data)
        col_stds = np.std(result.data, axis=0)
        np.testing.assert_allclose(col_stds, 1.0, atol=1e-6)


class TestMinMaxScaler:
    def test_fit_transform(self, simple_data, simple_data_np):
        from sklearn.preprocessing import MinMaxScaler as SkScaler

        scaler = MinMaxScaler()
        result = scaler.fit_transform(simple_data)

        sk_scaler = SkScaler()
        sk_result = sk_scaler.fit_transform(simple_data_np)

        np.testing.assert_allclose(result.data, sk_result, rtol=1e-4, atol=1e-4)

    def test_range(self, simple_data):
        scaler = MinMaxScaler()
        result = scaler.fit_transform(simple_data)
        assert float(np.min(result.data)) >= -1e-6
        assert float(np.max(result.data)) <= 1.0 + 1e-6

    def test_custom_range(self, simple_data, simple_data_np):
        from sklearn.preprocessing import MinMaxScaler as SkScaler

        scaler = MinMaxScaler(feature_range=(-1.0, 1.0))
        result = scaler.fit_transform(simple_data)

        sk_scaler = SkScaler(feature_range=(-1.0, 1.0))
        sk_result = sk_scaler.fit_transform(simple_data_np)

        np.testing.assert_allclose(result.data, sk_result, rtol=1e-4, atol=1e-4)


class TestLabelEncoder:
    def test_fit_transform(self, labeled_data, labeled_data_np):
        from sklearn.preprocessing import LabelEncoder as SkEncoder

        encoder = LabelEncoder()
        result = encoder.fit_transform(labeled_data)

        sk_encoder = SkEncoder()
        sk_result = sk_encoder.fit_transform(labeled_data_np)

        np.testing.assert_array_equal(result.data.flatten(), sk_result.astype(np.float32))

    def test_inverse_transform(self, labeled_data):
        encoder = LabelEncoder()
        encoded = encoder.fit_transform(labeled_data)
        decoded = encoder.inverse_transform(encoded)

        np.testing.assert_array_almost_equal(
            decoded.data.flatten(), labeled_data.data.flatten()
        )

    def test_classes(self, labeled_data):
        encoder = LabelEncoder()
        encoder.fit(labeled_data)
        assert encoder.classes_ == [0.0, 1.0, 2.0]


class TestOneHotEncoder:
    def test_fit_transform(self):
        X = NdArray.from_numpy(np.array([[0, 1], [1, 2], [2, 0], [0, 1]], dtype=np.float32))
        encoder = OneHotEncoder()
        result = encoder.fit_transform(X)
        assert result.shape[0] == 4
        assert result.shape[1] == 6

    def test_each_row_has_two_ones(self):
        X = NdArray.from_numpy(np.array([[0, 1], [1, 2], [2, 0], [0, 1]], dtype=np.float32))
        encoder = OneHotEncoder()
        result = encoder.fit_transform(X)
        for i in range(4):
            row_sum = sum(result.data[i, j] for j in range(6))
            assert row_sum == 2.0

    def test_output_shape(self):
        X = NdArray.from_numpy(np.array([[0, 1], [1, 2], [2, 0]], dtype=np.float32))
        encoder = OneHotEncoder()
        result = encoder.fit_transform(X)
        assert result.shape[0] == 3
        assert result.shape[1] == 6
