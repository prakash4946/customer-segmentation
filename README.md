# Customer Segmentation

K-means clustering implemented from scratch (k-means++ seeding, multiple
restarts, Lloyd's algorithm) with PCA via SVD for a 2-D view, silhouette
score to choose the number of clusters, and raw-unit cluster profiles a
marketing team could actually act on. No scikit-learn.

## Approach

- **Data (synthetic):** 1,800 customers drawn from four latent
  behavioural archetypes (bargain hunters, loyal regulars, premium
  enthusiasts, dormant accounts) with overlapping lognormal spreads, in
  `src/data.py`. The true archetype is used only to sanity-check clusters
  afterwards, never by the algorithm. Not real customers.
- **Preprocessing:** log1p on skewed money/count features, then
  standardisation -- otherwise monetary spend alone would dominate
  Euclidean distance.
- **Choosing k:** silhouette score for k in 2..8
  (k=2: 0.338 | k=3: 0.384 | k=4: 0.366 | k=5: 0.322 | k=6: 0.274 | k=7: 0.259 | k=8: 0.251). Chosen k = **3**
  (silhouette 0.384).
- **PCA:** first two components explain 49.6% and 19.8% of variance;
  loadings are in `results.json`.

## Cluster profiles (raw-unit means)

| Cluster | Size | Recency (days) | Orders | Spend | Avg basket | Discount share | App sessions/mo | Dominant true archetype |
|---|---|---|---|---|---|---|---|---|
| 0 | 373 (21%) | 140 | 3.2 | 154 | 50 | 0.28 | 1.8 | dormant_accounts (100%) |
| 1 | 544 (30%) | 29 | 14.8 | 682 | 47 | 0.65 | 10.3 | bargain_hunters (99%) |
| 2 | 883 (49%) | 9 | 28.8 | 2,962 | 108 | 0.15 | 22.0 | loyal_regulars (63%) |

Note the honest wrinkle: silhouette preferred k=3 over the four latent
archetypes, merging loyal regulars and premium enthusiasts into one
high-engagement cluster (they differ mainly in basket size). That is a
real property of silhouette on overlapping clusters, not a bug -- and a
reminder to sanity-check k against business usefulness, not just a score.

Reading the table is the deliverable: e.g. a high-recency, low-frequency
cluster is a reactivation target, while a high-spend, low-discount cluster
should not be sent blanket discount codes. The dominant-archetype column
shows how cleanly the unsupervised clusters line up with the simulated
ground truth (they overlap by design, so purity below 100% is expected).

## How to run

```bash
pip install -r requirements.txt
python3 train.py                          # writes results.json
python3 -m unittest discover -s tests     # unit tests
```

## Limitations

- Silhouette favours round, equally-sized clusters; real customer bases
  are a continuum, so treat segments as a communication tool, not truth.
- K-means depends on feature scaling choices; different weights (e.g.
  emphasising recency) give different, also-defensible segments.
- Static snapshot: no migration between segments over time, which is
  where the commercial value usually is. A production version would
  re-score monthly and track transitions.
- Synthetic archetypes are cleaner than reality; expect lower silhouette
  and messier profiles on real data.
