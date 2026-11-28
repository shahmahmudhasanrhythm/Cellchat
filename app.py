"""CellChat web app.   Run:  streamlit run app.py"""
import numpy as np
import pandas as pd
import streamlit as st

from cellchat.annotate import annotate_clusters
from cellchat.evaluate import cell_labels, evaluate
from cellchat.explain import answer_question, explain_cluster, llm_available
from cellchat.knowledge import describe
from cellchat.pipeline import has_scanpy, run_lite
from cellchat.plotting import cell_map
from cellchat.synthetic import make_dataset

st.set_page_config(page_title="CellChat", page_icon="🔬", layout="wide")
st.title("🔬 CellChat")
st.caption("Cluster single-cell RNA data, name the cell types from marker genes, and ask an AI to explain them, using only the evidence.")

SOURCES = ["PBMC 3k (real data, needs scanpy)", "Upload .h5ad (needs scanpy)", "Synthetic demo (works offline)"]
with st.sidebar:
    source = st.selectbox("Data", SOURCES, index=0 if has_scanpy() else 2)
    resolution = st.slider("Clustering resolution (scanpy)", 0.1, 2.0, 0.5, 0.1,
                           help="Higher = more, smaller clusters.")
    uploaded = st.file_uploader("AnnData file", type=["h5ad"]) if source.startswith("Upload") else None
    run = st.button("Run analysis", type="primary", use_container_width=True)
    st.divider()
    st.caption("LLM: " + ("connected ✅" if llm_available() else "not configured (template explanations). Set LLM_BASE_URL, LLM_API_KEY, LLM_MODEL."))


def analyse(source, resolution, uploaded):
    reference = None
    if source.startswith("Synthetic"):
        X, genes, truth = make_dataset(cells_per_type=80, seed=0)
        ids = [f"cell{i}" for i in range(len(truth))]
        res = run_lite(X, genes, ids)
        reference = pd.Series(truth, index=ids)
    else:
        if not has_scanpy():
            st.error("Install scanpy first:  pip install 'scanpy[leiden]'")
            st.stop()
        from cellchat.pipeline import load_pbmc3k, load_pbmc3k_reference_labels, run_scanpy
        if source.startswith("PBMC"):
            adata = load_pbmc3k()
            reference = load_pbmc3k_reference_labels()
        else:
            import anndata
            adata = anndata.read_h5ad(uploaded)
        res = run_scanpy(adata, resolution=resolution)
    ann = annotate_clusters(res.cluster_genes)
    return res, ann, reference


if run:
    if source.startswith("Upload") and uploaded is None:
        st.warning("Choose a file first.")
        st.stop()
    with st.spinner("Normalising → PCA → clustering → marker genes → annotation…"):
        st.session_state.result = analyse(source, resolution, uploaded)
        st.session_state.chat = []

if "result" not in st.session_state:
    st.info("Pick a dataset and press **Run analysis**.")
    st.stop()

res, ann, reference = st.session_state.result
obs = res.obs()
pred = cell_labels(res.clusters, ann)
pred.index = obs.index
obs["cell type"] = pred.values

tab_map, tab_clusters, tab_eval, tab_chat = st.tabs(["🗺️ Map", "🧬 Clusters", "📏 Accuracy", "💬 Ask"])

with tab_map:
    c1, c2 = st.columns(2)
    c1.pyplot(cell_map(obs, "cluster", f"Clusters ({res.backend})"))
    c2.pyplot(cell_map(obs, "cell type", "Predicted cell types"))

with tab_clusters:
    sizes = obs["cluster"].value_counts()
    table = pd.DataFrame([
        {"cluster": c, "cells": int(sizes.get(c, 0)), "cell type": a.cell_type, "score": a.score,
         "lead over runner-up": a.margin, "runner-up": a.runner_up, "evidence": ", ".join(a.evidence)}
        for c, a in ann.items()
    ])
    st.dataframe(table, hide_index=True, use_container_width=True)
    chosen = st.selectbox("Explain cluster", list(ann))
    a = ann[chosen]
    st.markdown(explain_cluster(chosen, a, res.cluster_genes[chosen]))
    with st.expander("Top genes and what they do"):
        top = res.cluster_genes[chosen][:20]
        info = describe(top)
        st.table(pd.DataFrame({"gene": top, "known function": [info.get(g, "") for g in top]}))

with tab_eval:
    if reference is None:
        st.info("No expert labels for this dataset.")
    else:
        report = evaluate(pred, reference, res.clusters)
        m1, m2, m3 = st.columns(3)
        m1.metric("Cells compared", report["n_cells"])
        m2.metric("Accuracy vs expert labels", f"{report['accuracy']:.1%}")
        m3.metric("Cluster agreement (ARI)", f"{report.get('cluster_ari', np.nan):.2f}")
        st.write("Share of each expert cell type that CellChat labelled correctly:")
        st.bar_chart(pd.Series(report["per_type_recall"]))
        st.write("Confusion table (rows: expert, columns: CellChat):")
        st.dataframe(report["confusion"], use_container_width=True)

with tab_chat:
    for m in st.session_state.get("chat", []):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    if q := st.chat_input("e.g. Why is cluster 3 called NK cells and not CD8 T cells?"):
        st.session_state.chat.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        reply = answer_question(q, ann, res.cluster_genes, history=st.session_state.chat[:-1])
        st.session_state.chat.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.markdown(reply)
