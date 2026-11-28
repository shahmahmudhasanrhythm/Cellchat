import numpy as np
import pandas as pd
import pytest

from cellchat import explain
from cellchat.annotate import UNKNOWN, annotate_clusters, score_cluster
from cellchat.evaluate import cell_labels, evaluate
from cellchat.knowledge import GENE_INFO, MARKERS
from cellchat.markers import rank_genes
from cellchat.pipeline import run_lite
from cellchat.synthetic import make_dataset


def test_every_marker_has_a_description():
    missing = {g for genes in MARKERS.values() for g in genes} - set(GENE_INFO)
    assert not missing, f"add descriptions for {missing}"


def test_score_prefers_top_ranked_markers():
    s = score_cluster(["MS4A1", "CD79A", "GENE1", "LYZ"])
    assert max(s, key=s.get) == "B cells"


def test_unknown_when_no_markers():
    ann = annotate_clusters({"0": ["GENE1", "GENE2", "GENE3"]})
    assert ann["0"].cell_type == UNKNOWN


def test_rank_genes_finds_planted_marker():
    rng = np.random.default_rng(0)
    X = rng.poisson(1.0, size=(100, 5)).astype(float)
    labels = np.array(["a"] * 50 + ["b"] * 50)
    X[:50, 3] += 10
    ranked = rank_genes(X, labels, ["g0", "g1", "g2", "g3", "g4"])
    assert ranked["a"][0] == "g3"
    assert "g3" not in ranked["b"][:1]


@pytest.fixture(scope="module")
def synthetic_run():
    X, genes, truth = make_dataset(cells_per_type=60, seed=1)
    ids = [f"c{i}" for i in range(len(truth))]
    res = run_lite(X, genes, ids, seed=0)
    ann = annotate_clusters(res.cluster_genes)
    pred = cell_labels(res.clusters, ann)
    pred.index = ids
    return res, ann, pred, pd.Series(truth, index=ids)


def test_end_to_end_on_synthetic_data(synthetic_run):
    res, ann, pred, truth = synthetic_run
    report = evaluate(pred, truth, res.clusters)
    assert report["accuracy"] > 0.9, report["per_type_recall"]
    assert report["cluster_ari"] > 0.8
    assert res.embedding.shape == (len(truth), 2)


def test_offline_explanation_mentions_evidence(synthetic_run, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    res, ann, _, _ = synthetic_run
    c, a = next((c, a) for c, a in ann.items() if a.cell_type == "B cells")
    text = explain.explain_cluster(c, a, res.cluster_genes[c])
    assert "B cells" in text and any(g in text for g in a.evidence)


def test_llm_prompt_contains_only_given_evidence(synthetic_run, monkeypatch):
    res, ann, _, _ = synthetic_run
    sent = {}

    def fake_chat(messages, timeout=60):
        sent["messages"] = messages
        return "NK cells, because GNLY and NKG7."

    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setattr(explain, "chat", fake_chat)
    c, a = next((c, a) for c, a in ann.items() if a.cell_type == "NK cells")
    out = explain.explain_cluster(c, a, res.cluster_genes[c])
    assert out.startswith("NK cells")
    user = sent["messages"][1]["content"]
    assert "GNLY" in user and "Use ONLY the evidence" in sent["messages"][0]["content"]
