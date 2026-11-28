"""Run CellChat on the real PBMC 3k dataset and compare with expert labels.

    pip install "scanpy[leiden]"
    python scripts/evaluate_pbmc3k.py --resolution 0.5

Prints accuracy, per-type recall and the confusion table, and saves docs/pbmc3k_map.png.
Put the numbers in the README.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cellchat.annotate import annotate_clusters  # noqa: E402
from cellchat.evaluate import cell_labels, evaluate  # noqa: E402
from cellchat.pipeline import load_pbmc3k, load_pbmc3k_reference_labels, run_scanpy  # noqa: E402
from cellchat.plotting import cell_map  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--resolution", type=float, default=0.5)
args = ap.parse_args()

res = run_scanpy(load_pbmc3k(), resolution=args.resolution)
ann = annotate_clusters(res.cluster_genes)
pred = cell_labels(res.clusters, ann)
pred.index = res.cell_ids
report = evaluate(pred, load_pbmc3k_reference_labels(), res.clusters)

print(f"\nClusters: {len(ann)}   cells compared: {report['n_cells']}")
for c, a in ann.items():
    print(f"  cluster {c:>2}: {a.cell_type:<18} score={a.score:<6} lead={a.margin:<6} evidence={', '.join(a.evidence)}")
print(f"\nAccuracy vs expert labels: {report['accuracy']:.1%}")
print(f"Cluster agreement (ARI):   {report['cluster_ari']:.2f}")
print("\nRecall per expert cell type:")
for t, v in report["per_type_recall"].items():
    print(f"  {t:<20} {v:.0%}")
print("\nConfusion table:\n", report["confusion"])

obs = res.obs()
obs["cell type"] = pred.values
(ROOT / "docs").mkdir(exist_ok=True)
cell_map(obs, "cell type", f"PBMC 3k: CellChat annotation ({report['accuracy']:.0%} agree with experts)").savefig(
    ROOT / "docs" / "pbmc3k_map.png", dpi=130, bbox_inches="tight")
print("\nSaved docs/pbmc3k_map.png")
