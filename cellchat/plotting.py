from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def cell_map(obs: pd.DataFrame, color: str, title: str = ""):
    """2-D map of cells (UMAP or t-SNE), coloured by a column of `obs`."""
    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=110)
    groups = obs.groupby(color, observed=True)
    cmap = plt.get_cmap("tab20")
    for i, (name, g) in enumerate(groups):
        ax.scatter(g["x"], g["y"], s=6, color=cmap(i % 20), label=f"{name} ({len(g)})", linewidths=0)
        ax.text(g["x"].median(), g["y"].median(), str(name), fontsize=7, ha="center", weight="bold",
                bbox=dict(facecolor="white", alpha=0.7, linewidth=0, pad=1))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, markerscale=2, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    return fig
