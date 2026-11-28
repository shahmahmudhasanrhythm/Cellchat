"""Naming clusters: compare each cluster's top genes with known marker sets.

Input: for each cluster, a ranked list of genes that are more highly expressed
in that cluster than elsewhere (its "marker genes", from a statistical test).

Score for (cluster, cell type) = sum over that cell type's markers of
    1 / (1 + rank of the marker in the cluster's list)        if it is in the top N
A marker at the top of the list counts a lot; one at rank 40 counts a little.
We then normalise by the number of markers so big marker sets don't win just by being big.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .knowledge import MARKERS

UNKNOWN = "Unknown"


@dataclass
class Annotation:
    cluster: str
    cell_type: str
    score: float
    margin: float              # how far ahead of the runner-up (0 = tie)
    evidence: list[str]        # markers of the chosen type found in the cluster's top genes
    runner_up: str


def score_cluster(ranked_genes: list[str], markers: dict[str, list[str]] = MARKERS, top_n: int = 50) -> dict[str, float]:
    rank = {g.upper(): i for i, g in enumerate(ranked_genes[:top_n])}
    scores = {}
    for cell_type, genes in markers.items():
        s = sum(1.0 / (1 + rank[g]) for g in genes if g in rank)
        scores[cell_type] = s / np.sqrt(len(genes))
    return scores


def annotate_clusters(
    cluster_genes: dict[str, list[str]],
    markers: dict[str, list[str]] = MARKERS,
    top_n: int = 50,
    min_score: float = 0.05,
) -> dict[str, Annotation]:
    out = {}
    for cluster, genes in cluster_genes.items():
        scores = score_cluster(genes, markers, top_n)
        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        (best, s1), (second, s2) = ordered[0], ordered[1] if len(ordered) > 1 else ("", 0.0)
        top = {g.upper() for g in genes[:top_n]}
        evidence = [g for g in markers[best] if g in top]
        label = best if s1 >= min_score else UNKNOWN
        out[cluster] = Annotation(cluster, label, round(s1, 3), round(s1 - s2, 3), evidence, second)
    return out
