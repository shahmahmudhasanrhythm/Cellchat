"""How good are the annotations? Compare with expert labels."""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import adjusted_rand_score


def cell_labels(clusters, annotations) -> pd.Series:
    """Give every cell the cell type of its cluster."""
    mapping = {c: a.cell_type for c, a in annotations.items()}
    return pd.Series([mapping.get(str(c), "Unknown") for c in clusters])


def evaluate(predicted: pd.Series, reference: pd.Series, clusters=None) -> dict:
    """predicted and reference: per-cell labels with the same index (cell barcodes)."""
    common = predicted.index.intersection(reference.index)
    p, r = predicted.loc[common], reference.loc[common]
    per_type = (p == r).groupby(r).mean().sort_values()
    out = {
        "n_cells": int(len(common)),
        "accuracy": float((p == r).mean()),
        "per_type_recall": per_type.round(3).to_dict(),
        "confusion": pd.crosstab(r.rename("expert"), p.rename("CellChat")),
    }
    if clusters is not None:
        c = pd.Series(list(clusters), index=predicted.index).loc[common]
        # ARI: do our clusters group the same cells together as the experts? (1 = identical, 0 = random)
        out["cluster_ari"] = float(adjusted_rand_score(r, c))
    return out
