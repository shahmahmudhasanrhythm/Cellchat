"""Explaining clusters and answering questions, grounded in evidence.

The LLM never sees raw data. It sees:
  * the cluster's top marker genes (from the statistics),
  * the descriptions of those genes from knowledge.py (retrieval),
  * the rule-based annotation and its score.
It's told to use ONLY that evidence and to say "uncertain" when the evidence is weak.
That is what stops it from confidently making things up.

Works with any OpenAI-compatible chat API (Qwen/DashScope, DeepSeek, Groq, OpenAI,
or Gemini's OpenAI-compatible endpoint). Configure with environment variables:
    LLM_BASE_URL   e.g. https://dashscope.aliyuncs.com/compatible-mode/v1
    LLM_API_KEY
    LLM_MODEL      e.g. qwen-plus
Without a key, CellChat falls back to a template explanation.
"""
from __future__ import annotations

import os

import requests

from .annotate import UNKNOWN, Annotation
from .knowledge import MARKERS, describe

SYSTEM = (
    "You are a careful single-cell biologist. Use ONLY the evidence provided: marker genes, "
    "their descriptions, and annotation scores. Do not invent genes, numbers or papers. "
    "If the evidence is weak or conflicting, say so plainly. Answer in under 120 words."
)


def evidence_block(cluster: str, ann: Annotation, top_genes: list[str], n: int = 15) -> str:
    genes = top_genes[:n]
    info = describe(genes + ann.evidence)
    lines = [
        f"Cluster {cluster}",
        f"Top marker genes (most specific first): {', '.join(genes)}",
        f"Rule-based annotation: {ann.cell_type} (score {ann.score}, ahead of {ann.runner_up} by {ann.margin})",
        f"Known markers of {ann.cell_type} found in the top genes: {', '.join(ann.evidence) or 'none'}",
        "Gene descriptions:",
        *[f"  - {g}: {d}" for g, d in info.items()],
    ]
    return "\n".join(lines)


def offline_explanation(cluster: str, ann: Annotation) -> str:
    if ann.cell_type == UNKNOWN:
        return f"Cluster {cluster} doesn't match any known marker set well. It may be low-quality cells, doublets, or a cell type missing from the knowledge base."
    strength = "strong" if ann.margin > 0.15 else "moderate" if ann.margin > 0.05 else "weak"
    info = describe(ann.evidence)
    why = "; ".join(f"{g} ({d.split(';')[0].split(',')[0]})" for g, d in list(info.items())[:3])
    return (f"Cluster {cluster} looks like **{ann.cell_type}** ({strength} evidence; runner-up: {ann.runner_up}). "
            f"Key markers: {why}.")


def llm_available() -> bool:
    return bool(os.environ.get("LLM_API_KEY") and os.environ.get("LLM_BASE_URL") and os.environ.get("LLM_MODEL"))


def chat(messages: list[dict], timeout: int = 60) -> str:
    base = os.environ["LLM_BASE_URL"].rstrip("/")
    resp = requests.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['LLM_API_KEY']}", "Content-Type": "application/json"},
        json={"model": os.environ["LLM_MODEL"], "messages": messages, "temperature": 0.2},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def explain_cluster(cluster: str, ann: Annotation, top_genes: list[str]) -> str:
    if not llm_available():
        return offline_explanation(cluster, ann)
    prompt = evidence_block(cluster, ann, top_genes) + "\n\nWhat cell type is this cluster most likely, and why?"
    try:
        return chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
    except (requests.RequestException, KeyError, IndexError) as e:
        return offline_explanation(cluster, ann) + f"\n\n_(LLM unavailable: {e.__class__.__name__})_"


def answer_question(question: str, annotations: dict[str, Annotation], cluster_genes: dict[str, list[str]],
                    history: list[dict] | None = None) -> str:
    """Chat about the whole dataset. All clusters' evidence goes in the prompt."""
    context = "\n\n".join(evidence_block(c, a, cluster_genes[c], n=10) for c, a in annotations.items())
    known = "\n".join(f"- {t}: {', '.join(g)}" for t, g in MARKERS.items())
    if not llm_available():
        return ("Set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL to chat. Meanwhile, here is the evidence I would use:\n\n"
                + context[:1500])
    messages = [{"role": "system", "content": SYSTEM + "\n\nKnown marker sets:\n" + known + "\n\nDATASET EVIDENCE:\n" + context}]
    messages += (history or [])[-6:]
    messages.append({"role": "user", "content": question})
    try:
        return chat(messages)
    except (requests.RequestException, KeyError, IndexError) as e:
        return f"The LLM call failed ({e.__class__.__name__}). Check your LLM_* settings."
