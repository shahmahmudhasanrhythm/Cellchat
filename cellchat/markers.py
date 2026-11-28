"""Finding each cluster's marker genes without scanpy (used by the 'lite' backend and tests).

For every cluster and gene we run a Wilcoxon rank-sum test (cells in the
cluster vs all other cells) and rank genes by the test statistic, keeping only
genes that are higher in the cluster. This is what scanpy's
rank_genes_groups(method="wilcoxon") does too.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def rank_genes(X: np.ndarray, labels: np.ndarray, genes: list[str], top_n: int = 50) -> dict[str, list[str]]:
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels).astype(str)
    # Rank every gene's values across all cells once (ties get the average rank).
    ranks = np.apply_along_axis(rankdata, 0, X)
    n = X.shape[0]
    result = {}
    for c in sorted(set(labels), key=lambda s: (len(s), s)):
        inside = labels == c
        n1, n2 = inside.sum(), n - inside.sum()
        if n1 == 0 or n2 == 0:
            continue
        r1 = ranks[inside].sum(axis=0)
        u = r1 - n1 * (n1 + 1) / 2
        z = (u - n1 * n2 / 2) / np.sqrt(n1 * n2 * (n + 1) / 12)   # normal approximation
        mean_diff = X[inside].mean(axis=0) - X[~inside].mean(axis=0)
        z = np.where(mean_diff > 0, z, -np.inf)                    # keep only up-regulated genes
        order = np.argsort(-z)[:top_n]
        result[c] = [genes[i] for i in order if np.isfinite(z[i])]
    return result
