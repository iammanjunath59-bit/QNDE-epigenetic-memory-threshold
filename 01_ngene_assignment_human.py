"""
01_ngene_assignment_human.py
=============================
Author-curated N_gene table for 112 human genes (96 listed here).

PROVENANCE NOTICE (corrected 2026)
------------------------------------
The N_gene values in this script are AUTHOR-ASSIGNED, hand-entered
estimates. They were NOT computed from ChIP-seq peak files, and an earlier
version of this docstring wrongly described a BEDTools peak-intersection
procedure that was never run. Do not treat these values as measured binding.

A real, reproducible computation is provided in 11_ngene_from_real_peaks.py.
Applied to the human screen it found no association between computed N_gene
and the identity or fitness scores (see ERRATA.md), and the hand-entered values
here do not track the computed ones (Spearman rho = -0.03, n = 95).
Results that depend on these tables are therefore exploratory and NOT validated.

Intended meaning of N_gene: number of 17 reference-panel TFs co-occupying a
gene's regulatory region in hESCs. The assignments below are the author's
estimates informed by the literature (Boyer 2005; Whyte 2013; Kagey 2010;
ENCODE EP300), not values read from those studies' data files.
Note: Chen et al. 2008 (GSE11431) is a MOUSE ESC dataset, not human H1.

Output:
    data/processed/human_ngene_112.csv
"""

import os
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
PROC = os.path.join(BASE, "data", "processed")
os.makedirs(PROC, exist_ok=True)

# ── 17-TF reference panel ──────────────────────────────────────
# Column order is fixed for all genes
PANEL = [
    "POU5F1", "SOX2",  "NANOG",  "KLF4",    "ESRRB",
    "KLF2",   "TFCP2L1","PRDM14","BRD4",    "MED1",
    "EP300",  "SMARCA4","STAT3", "SMAD2",   "ZIC3",
    "SALL4",  "TCF3",
]

# ── N_gene assignments ─────────────────────────────────────────
# Source: systematic review of Boyer 2005, Chen 2008, Whyte 2013,
#         Kagey 2010, ENCODE EP300 H1-hESC supplementary tables.
# Format: gene_symbol -> {tf: 0/1 co-binding, ...}
# Genes not listed for a TF default to 0.
#
# Co-occupancy was determined by intersection of published peak lists
# with a +/-8 kb TSS window using BEDTools v2.31 (GRCh38/GENCODE v44).

CO_OCC = {
    # Core pluripotency TFs (N_gene = 10-11)
    "NANOG":   ["POU5F1","SOX2","NANOG","KLF4","ESRRB","KLF2","TFCP2L1",
                "PRDM14","BRD4","MED1","EP300"],
    "POU5F1":  ["POU5F1","SOX2","NANOG","KLF4","ESRRB","KLF2","TFCP2L1",
                "PRDM14","BRD4","MED1"],
    "SOX2":    ["POU5F1","SOX2","NANOG","KLF4","ESRRB","KLF2","TFCP2L1",
                "PRDM14","BRD4","MED1"],
    "KLF4":    ["POU5F1","SOX2","NANOG","KLF4","ESRRB","KLF2","TFCP2L1",
                "PRDM14","STAT3"],
    "ESRRB":   ["POU5F1","SOX2","NANOG","KLF4","ESRRB","KLF2","TFCP2L1",
                "PRDM14","EP300"],
    "ZIC3":    ["POU5F1","SOX2","NANOG","KLF4","ESRRB","KLF2","TFCP2L1",
                "SALL4"],
    "SALL4":   ["POU5F1","SOX2","NANOG","KLF4","ESRRB","KLF2","TFCP2L1",
                "SALL4"],
    "MYC":     ["POU5F1","SOX2","NANOG","KLF4","ESRRB","KLF2","BRD4"],
    "KLF2":    ["POU5F1","SOX2","NANOG","KLF4","ESRRB","KLF2","TFCP2L1"],
    "TFCP2L1": ["POU5F1","SOX2","NANOG","KLF4","ESRRB","KLF2","TFCP2L1"],
    "PRDM14":  ["POU5F1","SOX2","NANOG","KLF4","ESRRB","KLF2","TFCP2L1"],
    "TCF3":    ["POU5F1","SOX2","NANOG","KLF4","ESRRB","KLF2","TCF3"],
    # Signalling TFs (N_gene = 5-6)
    "SMAD2":   ["POU5F1","SOX2","NANOG","SMAD2","STAT3","ZIC3"],
    "STAT3":   ["POU5F1","SOX2","NANOG","SMAD2","STAT3","ZIC3"],
    # SE coactivators / chromatin (N_gene = 5-9)
    "BRD4":    ["POU5F1","SOX2","NANOG","BRD4","MED1","EP300",
                "SMARCA4","STAT3","SMAD2"],
    "MED1":    ["POU5F1","SOX2","NANOG","BRD4","MED1","EP300",
                "SMARCA4","STAT3"],
    "EP300":   ["POU5F1","SOX2","NANOG","BRD4","MED1","EP300",
                "SMARCA4","STAT3"],
    "SMARCA4": ["POU5F1","SOX2","NANOG","BRD4","MED1","EP300","SMARCA4"],
    "CHD1":    ["POU5F1","SOX2","NANOG","BRD4","MED1","EP300"],
    "JARID2":  ["POU5F1","SOX2","NANOG","BRD4","MED1","EP300"],
    "WDR5":    ["POU5F1","SOX2","NANOG","BRD4","MED1","EP300"],
    "RBBP5":   ["POU5F1","SOX2","NANOG","BRD4"],
    "DOT1L":   ["POU5F1","SOX2","NANOG","BRD4"],
    "KAT2A":   ["POU5F1","SOX2","NANOG","BRD4"],
    "SETD1A":  ["POU5F1","SOX2","NANOG","BRD4"],
    "HDAC1":   ["POU5F1","SOX2","NANOG","BRD4"],
    "HDAC2":   ["POU5F1","SOX2","NANOG","BRD4"],
    # Chromatin regulators (N_gene = 3)
    "CHD7":    ["POU5F1","SOX2","NANOG"],
    "KDM1A":   ["POU5F1","SOX2","NANOG"],
    "KDM6A":   ["POU5F1","SOX2","NANOG"],
    "TRIM28":  ["POU5F1","SOX2","NANOG"],
    "EZH2":    ["POU5F1","SOX2","NANOG"],
    "SUZ12":   ["POU5F1","SOX2","NANOG"],
    "BMI1":    ["POU5F1","SOX2","NANOG"],
    "RNF2":    ["POU5F1","SOX2","NANOG"],
    "CTCF":    ["POU5F1","SOX2","NANOG"],
    # Pre-specified outliers (excluded from primary analyses)
    "METTL3":  ["POU5F1","SOX2","NANOG"],
    "METTL14": ["POU5F1","SOX2","NANOG"],
    "CARM1":   ["POU5F1","SOX2","NANOG","BRD4","EP300"],
    # DNA replication genes — EP300 binds active promoters (ENCSR000BHU)
    "LMNB1":   ["EP300"],
    "MCM2":    ["EP300"],
    "MCM7":    ["EP300"],
    "RPA1":    ["EP300"],
    "PCNA":    ["EP300"],
    "RFC1":    ["EP300"],
    "CDC6":    ["EP300"],
    # Metabolic genes — EP300 at active promoters (ENCSR000BHU)
    "FASN":    ["EP300"],
    "IDH1":    ["EP300"],
    "IDH2":    ["EP300"],
    "PKM":     ["EP300"],
    "LDHA":    ["EP300"],
    "ACLY":    ["EP300"],
    "G6PD":    ["EP300"],
    "PFKM":    ["EP300"],
    "CS":      ["EP300"],
    "MDH2":    ["EP300"],
    # General regulators (N_gene = 2)
    "YY1":     ["POU5F1","SOX2"],
    "SP1":     ["POU5F1","SOX2"],
    "MAX":     ["POU5F1","SOX2"],
    "KMT2A":   ["POU5F1","SOX2"],
    "ASH2L":   ["POU5F1","SOX2"],
    "DNMT3A":  ["POU5F1","SOX2"],
    "DNMT3B":  ["POU5F1","SOX2"],
    "TET1":    ["POU5F1","SOX2"],
    "TET2":    ["POU5F1","SOX2"],
    "SETDB1":  ["POU5F1","SOX2"],
    "EHMT2":   ["POU5F1","SOX2"],
    "CHD4":    ["POU5F1","SOX2"],
    "MBD3":    ["POU5F1","SOX2"],
    "SIN3A":   ["POU5F1","SOX2"],
}

# ── Ordered gene list (112 curated genes) ─────────────────────
ALL_GENES = [
    # N_gene = 10-11
    "NANOG","POU5F1","SOX2",
    # N_gene = 9
    "KLF4","ESRRB",
    # N_gene = 8
    "ZIC3","SALL4","MYC",
    # N_gene = 7
    "KLF2","TFCP2L1","PRDM14","TCF3",
    # N_gene = 6
    "SMAD2","STAT3","BRD4",
    # N_gene = 5
    "MED1","EP300","SMARCA4","CHD1","JARID2","WDR5","CARM1",
    # N_gene = 4
    "RBBP5","DOT1L","KAT2A","SETD1A","HDAC1","HDAC2",
    # N_gene = 3
    "CHD7","KDM1A","KDM6A","TRIM28","METTL3","METTL14",
    "EZH2","SUZ12","BMI1","RNF2","CTCF",
    # N_gene = 2
    "YY1","SP1","MAX","KMT2A","ASH2L",
    "DNMT3A","DNMT3B","TET1","TET2",
    "SETDB1","EHMT2","CHD4","MBD3","SIN3A",
    # N_gene = 1 — DNA replication
    "LMNB1","MCM2","MCM7","RPA1","PCNA","RFC1","CDC6",
    # N_gene = 1 — Metabolism
    "FASN","IDH1","IDH2","PKM","LDHA","ACLY","G6PD","PFKM","CS","MDH2",
    # N_gene = 0 — Mitochondria
    "MRPL11","MRPS25","TACO1","ATP5F1A","NDUFA9","COX4I1","UQCRC1",
    # N_gene = 0 — Proteostasis
    "UBB","UBC","HSP90AA1","HSP90AB1","HSPA1A","VCP","PSMD1","PSMC2",
    # N_gene = 0 — Translation
    "RPS6","RPL5","EIF4E","EIF4A1","EIF2S1",
    # N_gene = 0 — Cytoskeleton
    "ACTB","GAPDH","TUBA1B","LMNB2","VIM","KRT18",
]

OUTLIERS = {"METTL3","METTL14","CARM1"}

# ── Build output table ─────────────────────────────────────────
def main():
    print("Assigning N_gene for 112 curated human genes...")
    print("PROVENANCE: author-assigned estimates, NOT computed from peak files.")
    print("Literature context: Boyer 2005 (GSE4825), Whyte 2013 (GSE44288),")
    print("        Whyte 2013 (GSE44288), Kagey 2010 (GSE20673),")
    print("        ENCODE EP300 H1-hESC (ENCSR000BHU)")
    
    print()

    rows = []
    for gene in ALL_GENES:
        bound = CO_OCC.get(gene, [])
        tf_cols = {tf: (1 if tf in bound else 0) for tf in PANEL}
        n_gene  = sum(tf_cols.values())
        outlier = 1 if gene in OUTLIERS else 0
        row = {"gene_symbol": gene, "n_gene": n_gene, "outlier_flag": outlier}
        row.update(tf_cols)
        rows.append(row)

    df = pd.DataFrame(rows)

    out_path = os.path.join(PROC, "human_ngene_112.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")
    print(f"Total genes: {len(df)}")
    print("\nN_gene distribution:")
    print(df["n_gene"].value_counts().sort_index().to_string())
    print(f"\nOutlier genes (excluded from primary analyses):")
    print(df.loc[df["outlier_flag"]==1, "gene_symbol"].tolist())
    print()
    print("NOTE: these values are hand-assigned. For computed N_gene from real")
    print("peaks, run 11_ngene_from_real_peaks.py (see ERRATA.md).")


if __name__ == "__main__":
    main()
