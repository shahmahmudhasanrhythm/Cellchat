<p align="center"><img src="docs/card.svg" alt="WhyCell" width="100%"></p>

<p align="center">
  <a href="https://github.com/shahmahmudhasanrhythm/cellchat/actions/workflows/tests.yml"><img src="https://github.com/shahmahmudhasanrhythm/cellchat/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/license-MIT-5eead4" alt="MIT license">
</p>

<p align="center"><sub>formerly <b>CellChat</b></sub></p>

**Talk to your single-cell data.** WhyCell clusters single-cell RNA-seq data, names each cluster's cell type from its marker genes, and lets you ask an LLM questions like *"why is cluster 3 NK cells and not CD8 T cells?"* The LLM may answer only from the statistical evidence and a curated gene knowledge base, and the annotations are scored against expert labels.

The question behind it: can an AI explain a biology prediction using only real evidence, and can we check that it did?

<p align="center"><img src="docs/demo.gif" alt="WhyCell demo" width="640"></p>

## How it works

```
counts ──► normalise ──► variable genes ──► PCA ──► clusters ──► marker genes
                                                                     │
           knowledge base (markers + gene functions) ───────────────►├─► rule-based annotation + score
                                                                     └─► LLM explanation (evidence only)
```

1. **Pipeline** (`cellchat/pipeline.py`): the standard Scanpy workflow (QC, normalisation, highly variable genes, PCA, Leiden clustering, UMAP, Wilcoxon marker test). A NumPy/scikit-learn "lite" backend does the same steps with KMeans and t-SNE, so tests run anywhere.
2. **Annotation** (`cellchat/annotate.py`): each cluster's ranked marker genes are scored against known marker sets. A marker near the top of the list counts more. Every label comes with a score, a lead over the runner-up, and the evidence genes.
3. **Explanation** (`cellchat/explain.py`): the LLM gets the marker genes, their descriptions (retrieved from `knowledge.py`) and the scores. It's told to use only that and to say when the evidence is weak. It works with any OpenAI-compatible API (Qwen, DeepSeek, Groq, OpenAI…).
4. **Evaluation** (`cellchat/evaluate.py`): accuracy against the expert labels from the Scanpy PBMC 3k tutorial, per-type recall, a confusion table, and cluster agreement (ARI).

## Results

| Dataset | Cells | Accuracy vs expert labels | Cluster ARI |
|---|---|---|---|
| Synthetic (8 types, 640 cells) | 640 | 100% | 1.00 |
| **PBMC 3k (10x Genomics)** | 2,638 | *run `scripts/evaluate_pbmc3k.py`* | |

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

To chat with an LLM, set an OpenAI-compatible endpoint, for example Qwen on DashScope:

```bash
export LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
export LLM_API_KEY=...
export LLM_MODEL=qwen-plus
```

Without these settings you get template explanations, and everything else works.

## Tests

```bash
pip install -r requirements-dev.txt
pytest          # 7 tests: knowledge base, scoring, marker test, end-to-end on synthetic data, LLM prompt grounding
```

## Project structure

```
cellchat/
  knowledge.py   marker sets + gene descriptions (the retrieval source)
  pipeline.py    scanpy and lite backends
  markers.py     Wilcoxon marker-gene ranking in NumPy
  annotate.py    rank-weighted marker scoring
  explain.py     grounded LLM explanations and chat
  evaluate.py    accuracy, recall, confusion, ARI
  synthetic.py   fake datasets with known cell types
  plotting.py    cell maps
app.py           Streamlit UI
scripts/evaluate_pbmc3k.py
```

## Roadmap

- [ ] Report PBMC 3k accuracy in the table above
- [ ] **LLM vs rules:** have the LLM annotate from top genes *without* the rule-based label and measure which one is more accurate
- [ ] Add another tissue (e.g. lung, from a public atlas) with a cited marker source
- [ ] Sub-types: naive vs memory CD4 T cells (CCR7, S100A4)
- [ ] Compare with an automatic annotator such as CellTypist
