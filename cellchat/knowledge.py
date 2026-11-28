"""The knowledge base: which genes mark which immune cell types, and what each gene does.

These are the classic PBMC (blood immune cell) markers used in the Seurat and
Scanpy PBMC 3k tutorials. Every annotation CellChat makes, and every explanation
the LLM writes, must be grounded in this table. That's the "retrieval" in
retrieval-augmented generation (RAG).

To extend CellChat to another tissue, add marker sets here (e.g. from PanglaoDB
or CellMarker) and cite your source.
"""

# Cell type -> marker genes (most specific first)
MARKERS: dict[str, list[str]] = {
    "CD4 T cells": ["IL7R", "CD3D", "CD3E", "LDHB", "CCR7"],
    "CD8 T cells": ["CD8A", "CD8B", "CD3D", "CD3E"],
    "B cells": ["MS4A1", "CD79A", "CD79B", "CD19"],
    "NK cells": ["GNLY", "NKG7", "GZMB", "KLRD1"],
    "CD14+ Monocytes": ["CD14", "LYZ", "S100A8", "S100A9", "LGALS3"],
    "FCGR3A+ Monocytes": ["FCGR3A", "MS4A7"],
    "Dendritic cells": ["FCER1A", "CST3"],
    "Megakaryocytes": ["PPBP", "PF4"],
}

# Short, plain-language descriptions used as evidence for the LLM.
GENE_INFO: dict[str, str] = {
    "IL7R": "IL-7 receptor alpha (CD127); needed for T-cell survival, high on naive and memory T cells.",
    "CCR7": "Chemokine receptor that guides naive and central-memory T cells to lymph nodes.",
    "CD3D": "Part of the CD3 complex of the T-cell receptor; found on all T cells.",
    "CD3E": "Part of the CD3 complex of the T-cell receptor; found on all T cells.",
    "LDHB": "Lactate dehydrogenase B; relatively high in resting T cells.",
    "CD8A": "CD8 alpha co-receptor; marks cytotoxic (killer) T cells.",
    "CD8B": "CD8 beta co-receptor; marks cytotoxic (killer) T cells.",
    "MS4A1": "Encodes CD20, a surface protein of B cells (the target of rituximab).",
    "CD79A": "Ig-alpha, a signalling part of the B-cell receptor.",
    "CD79B": "Ig-beta, a signalling part of the B-cell receptor.",
    "CD19": "B-cell co-receptor present through most of B-cell development.",
    "GNLY": "Granulysin, a cytotoxic granule protein of NK cells and cytotoxic T cells.",
    "NKG7": "Natural killer granule protein 7; high in NK cells and cytotoxic T cells.",
    "GZMB": "Granzyme B, a protease NK cells and cytotoxic T cells use to kill target cells.",
    "KLRD1": "CD94, an NK-cell receptor subunit.",
    "CD14": "LPS co-receptor; marks classical monocytes.",
    "LYZ": "Lysozyme, an antimicrobial enzyme very abundant in monocytes.",
    "S100A8": "Calprotectin subunit; very high in monocytes and neutrophils.",
    "S100A9": "Calprotectin subunit; very high in monocytes and neutrophils.",
    "LGALS3": "Galectin-3; high in monocytes and macrophages.",
    "FCGR3A": "CD16, an Fc-gamma receptor on non-classical monocytes and NK cells.",
    "MS4A7": "Membrane protein expressed by monocytes, especially CD16+ (non-classical) ones.",
    "FCER1A": "High-affinity IgE receptor alpha chain; marks dendritic cells in blood.",
    "CST3": "Cystatin C; very high in dendritic cells, also in monocytes.",
    "PPBP": "Pro-platelet basic protein (CXCL7), made by megakaryocytes and platelets.",
    "PF4": "Platelet factor 4 (CXCL4), made by megakaryocytes and platelets.",
}


def describe(genes: list[str]) -> dict[str, str]:
    """Retrieve descriptions for the genes we have; unknown genes are simply skipped."""
    return {g: GENE_INFO[g] for g in genes if g in GENE_INFO}
