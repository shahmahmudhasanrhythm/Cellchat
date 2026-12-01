# Learning guide: how CellChat works

You picked "I build, you study". Work through this in order, with the code open. The exercises are the part that makes this *your* project.

**Important:** I couldn't install Scanpy in the environment I built this in, so the real-data path (`run_scanpy`, `scripts/evaluate_pbmc3k.py`, the PBMC option in the app) **has not been run yet**. The lite backend, the annotation, the LLM grounding and the evaluation are all tested. Your first job is in Week 1.

---

## Week 1: run it on real data

1. `pip install -r requirements.txt` (on your laptop or the AICB server).
2. `python scripts/evaluate_pbmc3k.py`. This downloads PBMC 3k, runs the whole pipeline and prints the accuracy against expert labels.
3. If it crashes, read the error, fix it, and commit the fix. Debugging someone else's pipeline is a real research skill.
4. Put the accuracy and ARI in the README table, and add `docs/pbmc3k_map.png` to the README.

**Read alongside:** the official Scanpy "Preprocessing and clustering 3k PBMCs" tutorial. `run_scanpy` follows it step by step, so compare them line by line.

## Week 2: what each pipeline step does, and why

**Read:** the docstring at the top of `cellchat/pipeline.py`, then `run_lite`, which is the same steps in plain NumPy/scikit-learn so nothing is hidden.

- **Normalise + log1p:** cells are sequenced to different depths, so we divide by each cell's total. `log1p` stops a few huge genes from dominating.
- **Highly variable genes:** a gene that's the same in every cell can't tell cell types apart.
- **PCA:** about 2,000 genes compressed to about 40 numbers per cell. This connects straight to your linear algebra course: PCA is the eigenvectors of the covariance matrix.
- **Clustering:** Leiden finds communities in a nearest-neighbour graph; the lite backend uses KMeans.
- **UMAP / t-SNE is only for pictures.** Distances on the 2-D map are distorted, so never cluster on it.

**Exercise:** in `run_lite`, print the fraction of variance explained by the first 10 PCs (`PCA(...).explained_variance_ratio_`). Plot it. Where does the curve flatten?

## Week 3: marker genes and statistics

**Read:** `cellchat/markers.py`

For each gene, the Wilcoxon rank-sum test asks: *are this cluster's values generally higher than everyone else's?* It uses ranks instead of raw values, so a few extreme cells can't fool it.

**Exercise:** for the B-cell cluster in the synthetic demo, plot the expression of `MS4A1` in B cells vs all other cells as two histograms. Then compute the test by hand for that one gene, with `scipy.stats.mannwhitneyu`, and compare it with `rank_genes`.

## Week 4: annotation and grounded LLMs

**Read:** `cellchat/annotate.py`, `cellchat/knowledge.py`, `cellchat/explain.py`

- **Scoring:** `1 / (1 + rank)`. A marker at rank 0 counts 1.0; at rank 9 it counts 0.1. Dividing by √(number of markers) stops big marker lists from winning just by being long.
- **Margin:** the gap to the runner-up. A label with a small margin is a guess, and the app says so.
- **Grounding:** the LLM gets only `evidence_block(...)`. Read the `SYSTEM` prompt. `tests/test_cellchat.py::test_llm_prompt_contains_only_given_evidence` checks what is actually sent.

**Why this matters:** a model (here, statistics + rules) makes a prediction, and an LLM explains it *using only what the model actually saw*. Explainable AI in biology is an active research area, and this is a small test bed where you can actually measure whether the explanations stay faithful to the evidence.

## Then: the experiment that makes this a research project

**LLM vs rules.** Write `llm_annotate(top_genes)` that asks the LLM for the cell type from the top 20 genes alone, without the rule-based label. Run it on every PBMC 3k cluster and compare its accuracy with `annotate_clusters`. Then try:
- giving it gene descriptions vs not (does retrieval help?)
- Qwen vs another model
- top 5 vs top 20 genes

Put the results in a table. "Retrieval improved LLM cell-type annotation from X% to Y% on PBMC 3k" is a real finding, and exactly the kind of thing a lab wants to see from an undergraduate.

## Questions you should be able to answer

- Why normalise by library size, and why take the log?
- Why can't you cluster on the UMAP?
- What does the Wilcoxon test compare?
- What is ARI, and why is it different from accuracy?
- How do you stop an LLM from making up a cell type explanation? How would you *measure* whether it's still doing it?
