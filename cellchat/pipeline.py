"""From raw counts to clusters, marker genes and a 2-D map.

Two backends:
* "scanpy" (default when installed): the standard field tool. Leiden clustering, UMAP.
* "lite": NumPy + scikit-learn only (KMeans, t-SNE). Used in tests and when scanpy
  isn't installed. Same steps, simpler algorithms.

The steps (same in both):
 1. normalise: divide each cell by its total counts (x 10,000), then log1p.
    Cells are sequenced to different depths; this makes them comparable.
 2. highly variable genes: keep genes that differ a lot between cells.
    Genes that are the same everywhere can't tell cell types apart.
 3. scale + PCA: compress ~2,000 genes into ~40 numbers per cell.
 4. cluster: group cells that are close in PCA space.
 5. marker genes: for each cluster, which genes are higher there than elsewhere?
 6. 2-D map (UMAP / t-SNE) for plotting only. Never cluster on the 2-D map.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PipelineResult:
    cell_ids: list[str]
    clusters: np.ndarray            # cluster id per cell (as strings)
    embedding: np.ndarray           # n_cells x 2, for plotting
    cluster_genes: dict[str, list[str]]  # cluster -> ranked marker genes
    backend: str

    def obs(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"cluster": self.clusters, "x": self.embedding[:, 0], "y": self.embedding[:, 1]},
            index=self.cell_ids,
        )


def has_scanpy() -> bool:
    try:
        import scanpy  # noqa: F401
        return True
    except ImportError:
        return False


# --------------------------------------------------------------------------- lite
def run_lite(X: np.ndarray, genes: list[str], cell_ids: list[str] | None = None,
             n_clusters: int | None = None, n_hvg: int = 1000, n_pcs: int = 30, seed: int = 0) -> PipelineResult:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score

    from .markers import rank_genes

    X = np.asarray(X, dtype=float)
    cell_ids = cell_ids or [f"cell{i}" for i in range(X.shape[0])]
    totals = X.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1
    logn = np.log1p(X / totals * 1e4)

    mean = logn.mean(axis=0)
    disp = logn.var(axis=0) / (mean + 1e-6)
    hvg = np.argsort(-disp)[: min(n_hvg, X.shape[1])]
    Z = logn[:, hvg]
    Z = (Z - Z.mean(axis=0)) / (Z.std(axis=0) + 1e-8)
    Z = np.clip(Z, -10, 10)

    n_pcs = min(n_pcs, Z.shape[0] - 1, Z.shape[1])
    pcs = PCA(n_components=n_pcs, random_state=seed).fit_transform(Z)

    if n_clusters is None:
        # try several k and keep the one whose clusters are most clearly separated
        best_k, best_s = 2, -1.0
        for k in range(4, min(13, X.shape[0] // 10)):
            lab = KMeans(k, n_init=5, random_state=seed).fit_predict(pcs)
            s = silhouette_score(pcs, lab, sample_size=min(2000, len(lab)), random_state=seed)
            if s > best_s:
                best_k, best_s = k, s
        n_clusters = best_k
    labels = KMeans(n_clusters, n_init=10, random_state=seed).fit_predict(pcs).astype(str)

    emb = TSNE(n_components=2, random_state=seed, init="pca",
               perplexity=min(30, max(5, X.shape[0] // 20))).fit_transform(pcs)
    cluster_genes = rank_genes(logn, labels, list(genes))
    return PipelineResult(cell_ids, labels, emb, cluster_genes, "lite")


# --------------------------------------------------------------------------- scanpy
def run_scanpy(adata, resolution: float = 0.5, seed: int = 0) -> PipelineResult:
    """Standard Scanpy workflow (as in the official PBMC 3k tutorial)."""
    import scanpy as sc

    adata = adata.copy()
    adata.var_names_make_unique()
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    # Drop likely doublets (too many genes) and dying cells (lots of mitochondrial RNA)
    adata = adata[(adata.obs.n_genes_by_counts < 2500) & (adata.obs.pct_counts_mt < 5)].copy()

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.raw = adata  # keep all genes for the marker test
    sc.pp.highly_variable_genes(adata, min_mean=0.0125, max_mean=3, min_disp=0.5)
    adata = adata[:, adata.var.highly_variable].copy()
    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, svd_solver="arpack", random_state=seed)
    sc.pp.neighbors(adata, n_neighbors=10, n_pcs=40, random_state=seed)
    sc.tl.leiden(adata, resolution=resolution, flavor="igraph", n_iterations=2, directed=False, random_state=seed)
    sc.tl.umap(adata, random_state=seed)
    sc.tl.rank_genes_groups(adata, "leiden", method="wilcoxon", use_raw=True)

    names = pd.DataFrame(adata.uns["rank_genes_groups"]["names"])
    cluster_genes = {str(c): names[c].head(50).tolist() for c in names.columns}
    return PipelineResult(list(adata.obs_names), adata.obs["leiden"].astype(str).to_numpy(),
                          adata.obsm["X_umap"], cluster_genes, "scanpy")


def load_pbmc3k():
    """10x Genomics PBMC 3k: 2,700 blood immune cells. Downloaded by scanpy on first use."""
    import scanpy as sc
    return sc.datasets.pbmc3k()


def load_pbmc3k_reference_labels() -> pd.Series:
    """Expert cell-type labels from the Scanpy tutorial, keyed by cell barcode."""
    import scanpy as sc
    ref = sc.datasets.pbmc3k_processed()
    return ref.obs["louvain"].astype(str)
