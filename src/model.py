"""K-means (k-means++ seeding), PCA via SVD, and silhouette score."""
from __future__ import annotations

import numpy as np


class KMeans:
    """Lloyd's algorithm with k-means++ initialisation and restarts."""

    def __init__(self, n_clusters=4, max_iter=300, n_init=6, seed=7, tol=1e-6):
        if n_clusters < 2:
            raise ValueError("n_clusters must be at least 2")
        self.n_clusters, self.max_iter = n_clusters, max_iter
        self.n_init, self.seed, self.tol = n_init, seed, tol

    def _kmeans_plus_plus(self, X, rng):
        n = len(X)
        centres = [X[rng.integers(n)]]
        closest_sq = ((X - centres[0]) ** 2).sum(axis=1)
        for _ in range(1, self.n_clusters):
            probs = closest_sq / closest_sq.sum()
            nxt = X[rng.choice(n, p=probs)]
            centres.append(nxt)
            closest_sq = np.minimum(closest_sq, ((X - nxt) ** 2).sum(axis=1))
        return np.array(centres)

    def _single_run(self, X, rng):
        centres = self._kmeans_plus_plus(X, rng)
        labels = np.zeros(len(X), dtype=int)
        for iteration in range(self.max_iter):
            distances = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
            new_labels = distances.argmin(axis=1)
            new_centres = centres.copy()
            for k in range(self.n_clusters):
                members = X[new_labels == k]
                if len(members):  # empty cluster keeps its old centre
                    new_centres[k] = members.mean(axis=0)
            shift = float(np.linalg.norm(new_centres - centres))
            centres, labels = new_centres, new_labels
            if shift < self.tol:
                break
        inertia = float(((X - centres[labels]) ** 2).sum())
        return centres, labels, inertia, iteration + 1

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.seed)
        runs = [self._single_run(X, rng) for _ in range(self.n_init)]
        centres, labels, inertia, n_iter = min(runs, key=lambda r: r[2])
        self.cluster_centers_, self.labels_ = centres, labels
        self.inertia_, self.n_iter_ = inertia, n_iter
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        distances = ((X[:, None, :] - self.cluster_centers_[None, :, :]) ** 2).sum(axis=2)
        return distances.argmin(axis=1)


def silhouette_score(X, labels, sample_size=900, seed=5) -> float:
    """Mean silhouette width, computed on a subsample for speed.

    For each point: a = mean distance to its own cluster, b = mean
    distance to the nearest other cluster, s = (b - a) / max(a, b).
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    clusters = np.unique(labels)
    if len(clusters) < 2:
        raise ValueError("silhouette needs at least two clusters")
    rng = np.random.default_rng(seed)
    if len(X) > sample_size:
        idx = rng.choice(len(X), size=sample_size, replace=False)
        X, labels = X[idx], labels[idx]
    # Pairwise Euclidean distances on the sample.
    sq = (X ** 2).sum(axis=1)
    dist = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0))
    scores = []
    for i in range(len(X)):
        own = labels == labels[i]
        own[i] = False
        if own.sum() == 0:
            scores.append(0.0)
            continue
        a = dist[i, own].mean()
        b = min(dist[i, labels == c].mean() for c in clusters if c != labels[i])
        scores.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(scores))


class PCA:
    """Principal component analysis via SVD of the centred data matrix."""

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        centred = X - self.mean_
        _, singular, vt = np.linalg.svd(centred, full_matrices=False)
        self.components_ = vt[:self.n_components]
        variance = singular ** 2 / (len(X) - 1)
        self.explained_variance_ratio_ = variance[:self.n_components] / variance.sum()
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)
