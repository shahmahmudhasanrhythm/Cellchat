"""Fake single-cell data with known cell types, for tests and offline demos.

Each cell gets random background expression; genes in its cell type's marker
list are switched ON (several-fold higher), plus a type-specific program of
unnamed genes. Counts are Poisson-sampled, with a
different total per cell ("library size"), like real droplet data.
"""
from __future__ import annotations

import numpy as np

from .knowledge import MARKERS


def make_dataset(cells_per_type: int = 80, n_background: int = 300, fold: float = 8.0,
                 program_size: int = 20, seed: int = 0):
    rng = np.random.default_rng(seed)
    marker_genes = sorted({g for genes in MARKERS.values() for g in genes})
    genes = marker_genes + [f"GENE{i:04d}" for i in range(n_background)]
    base = rng.gamma(shape=0.6, scale=1.0, size=len(genes)) + 0.05
    X, labels = [], []
    for cell_type, markers in MARKERS.items():
        mu = base.copy()
        for g in markers:
            mu[genes.index(g)] *= fold
        # Real cell types differ in hundreds of genes, not just the famous markers.
        # Give each type its own "program" of unnamed genes that are also higher.
        program = rng.choice(np.arange(len(marker_genes), len(genes)), size=program_size, replace=False)
        mu[program] *= fold / 2
        # a little per-type variation in background genes, like real biology
        mu *= rng.lognormal(0, 0.15, size=len(genes))
        for _ in range(cells_per_type):
            size = rng.lognormal(0, 0.3)
            X.append(rng.poisson(mu * size * 1.5))
            labels.append(cell_type)
    order = rng.permutation(len(labels))
    return np.array(X, dtype=float)[order], genes, np.array(labels)[order]
