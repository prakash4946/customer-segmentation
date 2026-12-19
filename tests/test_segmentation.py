import unittest

import numpy as np

from src.data import generate_customers, prepare_features
from src.model import PCA, KMeans, silhouette_score


class TestData(unittest.TestCase):
    def test_generation_and_scaling(self):
        frame = generate_customers(600, seed=1)
        self.assertEqual(len(frame), 600)
        X, names = prepare_features(frame)
        self.assertEqual(X.shape, (600, len(names)))
        np.testing.assert_allclose(X.mean(axis=0), 0, atol=1e-8)


class TestKMeans(unittest.TestCase):
    def test_recovers_two_blobs(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(-4, 0.4, (150, 2)), rng.normal(4, 0.4, (150, 2))])
        model = KMeans(n_clusters=2).fit(X)
        sizes = sorted(np.bincount(model.labels_).tolist())
        self.assertEqual(sizes, [150, 150])
        self.assertGreater(silhouette_score(X, model.labels_), 0.7)

    def test_predict_matches_labels(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(200, 3))
        model = KMeans(n_clusters=3).fit(X)
        np.testing.assert_array_equal(model.predict(X), model.labels_)

    def test_silhouette_rejects_single_cluster(self):
        with self.assertRaises(ValueError):
            silhouette_score(np.zeros((10, 2)), np.zeros(10, dtype=int))


class TestPCA(unittest.TestCase):
    def test_explained_variance_and_shape(self):
        rng = np.random.default_rng(2)
        # Data mostly along the first axis.
        X = np.column_stack([rng.normal(0, 5, 400), rng.normal(0, 0.5, 400),
                             rng.normal(0, 0.5, 400)])
        pca = PCA(n_components=2).fit(X)
        self.assertGreater(pca.explained_variance_ratio_[0], 0.9)
        self.assertEqual(pca.transform(X).shape, (400, 2))
        # Components are orthonormal.
        np.testing.assert_allclose(pca.components_ @ pca.components_.T,
                                   np.eye(2), atol=1e-8)


if __name__ == "__main__":
    unittest.main()
