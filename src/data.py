"""Synthetic customer behaviour data with four latent segments.

Customers are drawn from four behavioural archetypes (bargain hunters,
loyal regulars, premium enthusiasts, dormant accounts) with overlapping
distributions, so clustering has something real-but-imperfect to recover.
The true archetype is kept only to sanity-check the clusters; it is never
used by the algorithm. Synthetic data, not real customers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "recency_days", "frequency_orders", "monetary_spend",
    "avg_basket_value", "discount_share", "app_sessions_month",
    "support_tickets", "tenure_months",
]

# Archetype centres in raw units, ordered as FEATURES.
ARCHETYPES = {
    "bargain_hunters":    [24, 14, 620, 44, 0.62, 9, 1.2, 20],
    "loyal_regulars":     [9, 30, 1850, 62, 0.18, 16, 0.6, 44],
    "premium_enthusiasts": [6, 22, 3900, 177, 0.05, 26, 1.8, 30],
    "dormant_accounts":   [120, 3, 140, 47, 0.25, 1.5, 0.3, 52],
}
ARCHETYPE_SHARES = [0.30, 0.32, 0.18, 0.20]
# Relative spread per feature (coefficient of variation-ish, log scale).
SPREAD = np.array([0.55, 0.38, 0.45, 0.35, 0.45, 0.50, 0.80, 0.45])


def generate_customers(n: int = 1800, seed: int = 42) -> pd.DataFrame:
    if n < 200:
        raise ValueError("n must be at least 200")
    rng = np.random.default_rng(seed)
    names = list(ARCHETYPES)
    assignment = rng.choice(len(names), size=n, p=ARCHETYPE_SHARES)
    rows = []
    for idx, name in enumerate(names):
        centre = np.array(ARCHETYPES[name], dtype=float)
        count = int((assignment == idx).sum())
        # Lognormal noise around each centre keeps values positive and
        # gives the right-skew real customer metrics have.
        block = centre * rng.lognormal(mean=0.0, sigma=SPREAD, size=(count, len(centre)))
        block[:, 4] = np.clip(block[:, 4], 0, 0.95)      # discount share
        block[:, 0] = np.clip(block[:, 0], 0, 365)       # recency days
        block[:, 1] = np.maximum(np.round(block[:, 1]), 0)
        block[:, 6] = np.maximum(np.round(block[:, 6]), 0)
        frame = pd.DataFrame(block, columns=FEATURES)
        frame["true_segment"] = name
        rows.append(frame)
    out = pd.concat(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    return out.round(2)


def prepare_features(frame: pd.DataFrame) -> tuple[np.ndarray, list]:
    """Log-transform skewed money/count features, then standardise.

    Without this, monetary_spend (thousands) would dominate Euclidean
    distance and k-means would mostly sort customers by spend alone.
    """
    skewed = ["recency_days", "frequency_orders", "monetary_spend",
              "avg_basket_value", "app_sessions_month", "support_tickets",
              "tenure_months"]
    out = frame[FEATURES].astype(float).copy()
    for col in skewed:
        out[col] = np.log1p(out[col].clip(lower=0))
    X = out.to_numpy()
    mean, scale = X.mean(axis=0), X.std(axis=0)
    scale[scale == 0] = 1.0
    return (X - mean) / scale, list(out.columns)
