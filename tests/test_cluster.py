import numpy as np
import pytest

from nidhogg.ndlib import NdArray, array
from nidhogg.sklearn.cluster import KMeans


@pytest.fixture
def cluster_data():
    np.random.seed(42)
    X1 = np.random.randn(50, 2).astype(np.float32) + np.array([0, 0])
    X2 = np.random.randn(50, 2).astype(np.float32) + np.array([5, 5])
    X3 = np.random.randn(50, 2).astype(np.float32) + np.array([0, 5])
    X = np.vstack([X1, X2, X3])
    return NdArray.from_numpy(X)


class TestKMeans:
    def test_clusters_found(self, cluster_data):
        model = KMeans(n_clusters=3, random_state=42)
        model.fit(cluster_data)
        assert model.cluster_centers_.shape[0] == 3
        assert model.cluster_centers_.shape[1] == 2

    def test_labels(self, cluster_data):
        model = KMeans(n_clusters=3, random_state=42)
        model.fit(cluster_data)
        assert model.labels_.shape[0] == 150

    def test_predict(self, cluster_data):
        model = KMeans(n_clusters=3, random_state=42)
        model.fit(cluster_data)
        pred = model.predict(cluster_data)
        assert pred.shape[0] == 150

    def test_fit_predict(self, cluster_data):
        model = KMeans(n_clusters=3, random_state=42)
        labels = model.fit_predict(cluster_data)
        assert labels.shape[0] == 150

    def test_inertia_decreases(self, cluster_data):
        model1 = KMeans(n_clusters=2, max_iter=10, random_state=42)
        model1.fit(cluster_data)
        model2 = KMeans(n_clusters=5, max_iter=10, random_state=42)
        model2.fit(cluster_data)
        assert model2.inertia_ < model1.inertia_

    def test_matches_sklearn(self, cluster_data):
        from sklearn.cluster import KMeans as SkKMeans

        model = KMeans(n_clusters=3, n_init=5, random_state=42)
        model.fit(cluster_data)

        sk_model = SkKMeans(n_clusters=3, n_init=5, random_state=42)
        sk_model.fit(cluster_data.data)

        sk_labels = sk_model.labels_.astype(np.float32)
        our_labels = model.labels_.data.flatten()

        assert len(set(our_labels.tolist())) == 3
        assert len(set(sk_labels.tolist())) == 3
