"""Build docs/demo.gif: CellChat step by step on the synthetic demo data."""
import io
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cellchat.annotate import annotate_clusters  # noqa: E402
from cellchat.evaluate import cell_labels  # noqa: E402
from cellchat.explain import offline_explanation  # noqa: E402
from cellchat.pipeline import run_lite  # noqa: E402
from cellchat.synthetic import make_dataset  # noqa: E402

X, genes, truth = make_dataset(cells_per_type=80, seed=0)
res = run_lite(X, genes)
ann = annotate_clusters(res.cluster_genes)
obs = res.obs()
obs["type"] = cell_labels(res.clusters, ann).values
focus = next(c for c, a in ann.items() if a.cell_type == "NK cells")
PALETTE = ["#5eead4", "#a78bfa", "#f472b6", "#fbbf24", "#60a5fa", "#34d399", "#fb923c", "#f87171", "#c084fc", "#facc15"]
STEPS = [f"1 · {X.shape[0]} cells × {X.shape[1]} genes", "2 · Cluster similar cells",
         "3 · Name each cluster from its marker genes", "4 · Explain it, using only the evidence"]


def frame(step):
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=100)
    fig.patch.set_facecolor("#0b1020"); ax.set_facecolor("#0b1020")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    key = "cluster" if step == 1 else "type"
    for i, (name, g) in enumerate(obs.groupby(key)):
        if step == 0:
            ax.scatter(g.x, g.y, s=6, color="#64748b", linewidths=0)
            continue
        dim = step == 3 and str(g["cluster"].iloc[0]) != focus
        ax.scatter(g.x, g.y, color=PALETTE[i % len(PALETTE)], linewidths=0, alpha=0.15 if dim else 1, s=4 if dim else 8)
        if step >= 1:
            if not dim:
                ax.text(g.x.median(), g.y.median(), str(name), fontsize=8, ha="center", weight="bold", color="#0b1020",
                        bbox=dict(facecolor="white", alpha=0.85, linewidth=0, pad=1.2))
    if step == 3:
        text = offline_explanation(focus, ann[focus]).replace("**", "")
        fig.text(0.03, 0.03, "\n".join(textwrap.wrap(text, 80)), fontsize=8.5, color="#f8fafc",
                 va="bottom", bbox=dict(facecolor="#101a33", edgecolor="#5eead4", pad=6))
    fig.suptitle(STEPS[step], color="#f8fafc", fontsize=12, weight="bold", x=0.02, ha="left", y=0.97)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.17, top=0.9)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=128)


frames = [frame(i) for i in range(len(STEPS))]
(ROOT / "docs").mkdir(exist_ok=True)
frames[0].save(ROOT / "docs" / "demo.gif", save_all=True, append_images=frames[1:],
               duration=[1300, 1500, 1800, 3200], loop=0, optimize=True)
print("wrote docs/demo.gif")
