import numpy as np
import pytest

from nidhogg.ndlib import NdArray, array
from nidhogg.sklearn.decomposition import PCA


@pytest.fixture
def pca_data():
    np.random.seed(42)
    X = np.random.randn(100, 5).astype(np.float32)
    X[:, 1] = X[:, 0] * 2 + 0.1 * np.random.randn(100).astype(np.float32)
    X[:, 2] = X[:, 0] * 0.5 + 0.1 * np.random.randn(100).astype(np.float32)
    return NdArray.from_numpy(X)


class TestPCA:
    def test_n_components(self, pca_data):
        model = PCA(n_components=2)
        model.fit(pca_data)
        assert model.n_components_ == 2
        assert model.components_.shape[0] == 2
        assert model.components_.shape[1] == 5

    def test_transform_shape(self, pca_data):
        model = PCA(n_components=2)
        result = model.fit_transform(pca_data)
        assert result.shape[0] == 100
        assert result.shape[1] == 2

    def test_explained_variance(self, pca_data):
        model = PCA(n_components=3)
        model.fit(pca_data)
        assert model.explained_variance_ratio_ is not None
        total = sum(model.explained_variance_ratio_.data.flat[i] for i in range(3))
        assert total <= 1.0 + 1e-5
        assert total > 0.5

    def test_inverse_transform(self, pca_data):
        model = PCA(n_components=5)
        transformed = model.fit_transform(pca_data)
        reconstructed = model.inverse_transform(transformed)
        np.testing.assert_allclose(pca_data.data, reconstructed.data, atol=1e-4)

    def test_reduced_inverse_approximate(self, pca_data):
        model = PCA(n_components=2)
        transformed = model.fit_transform(pca_data)
        reconstructed = model.inverse_transform(transformed)
        mse = np.mean((pca_data.data - reconstructed.data) ** 2)
        assert mse < 1.0
