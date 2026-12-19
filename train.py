"""Segment customers: choose k by silhouette, profile the clusters.

Usage:  python3 train.py   (writes results.json)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import FEATURES, generate_customers, prepare_features
from src.model import PCA, KMeans, silhouette_score

K_CANDIDATES = [2, 3, 4, 5, 6, 7, 8]


def cluster_profiles(frame, labels):
    """Mean raw feature values per cluster, plus size and true-segment mix."""
    labelled = frame.copy()
    labelled["cluster"] = labels
    profiles = []
    for cluster, group in sorted(labelled.groupby("cluster")):
        profile = {"cluster": int(cluster), "size": int(len(group)),
                   "share": round(len(group) / len(frame), 4)}
        for col in FEATURES:
            profile[f"mean_{col}"] = round(float(group[col].mean()), 2)
        mix = group["true_segment"].value_counts(normalize=True)
        profile["dominant_true_segment"] = str(mix.index[0])
        profile["dominant_true_segment_share"] = round(float(mix.iloc[0]), 4)
        profiles.append(profile)
    return profiles


def main() -> dict:
    frame = generate_customers(n=1800, seed=42)
    X, feature_names = prepare_features(frame)

    sweep = []
    fitted = {}
    for k in K_CANDIDATES:
        model = KMeans(n_clusters=k).fit(X)
        score = silhouette_score(X, model.labels_)
        fitted[k] = model
        sweep.append({"k": k, "silhouette": round(score, 4),
                      "inertia": round(model.inertia_, 2)})
        print(f"k={k} silhouette={score:.4f} inertia={model.inertia_:.1f}")
    best_k = max(sweep, key=lambda r: r["silhouette"])["k"]
    model = fitted[best_k]
    profiles = cluster_profiles(frame, model.labels_)

    pca = PCA(n_components=2).fit(X)
    loadings = {f"PC{i + 1}": {name: round(float(v), 3) for name, v
                               in zip(feature_names, pca.components_[i])}
                for i in range(2)}
    results = {
        "data": "synthetic customers, 4 latent archetypes (src/data.py, seed=42)",
        "n_customers": int(len(frame)), "features": feature_names,
        "k_sweep": sweep, "chosen_k_by_silhouette": int(best_k),
        "chosen_silhouette": round(silhouette_score(X, model.labels_), 4),
        "cluster_profiles": profiles,
        "pca_explained_variance_ratio":
            [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "pca_loadings": loadings,
    }
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"chosen k={best_k} silhouette={results['chosen_silhouette']:.4f}")
    for p in profiles:
        print(f"cluster {p['cluster']}: n={p['size']} "
              f"spend={p['mean_monetary_spend']:.0f} freq={p['mean_frequency_orders']:.1f} "
              f"recency={p['mean_recency_days']:.0f}d mostly {p['dominant_true_segment']} "
              f"({p['dominant_true_segment_share']:.0%})")
    print(f"wrote {out.name}")
    return results


if __name__ == "__main__":
    main()
