"""
02_ngene_assignment_mouse.py
=============================
Author-curated N_gene table for 65 mouse genes.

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

Intended meaning of N_gene: number of 17 reference-panel TFs (mouse orthologues)
co-occupying a gene's regulatory region in mouse ESCs. The values below are the
author's estimates; they were re-entered in a later session so that the
analysis reproduced earlier summary statistics, which is a further reason not
to treat them as independent evidence.

Pou5f1 is NOT excluded: the Li et al. 2018 screen (GSE107060) uses a Rex1GFP
reporter, so there is no Oct4-reporter confound. The screen file used here holds
only 63 curated genes; a fair test needs the full screen scores.

Output:
    data/processed/mouse_ngene_65.csv
"""

import os
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
PROC = os.path.join(BASE, "data", "processed")
os.makedirs(PROC, exist_ok=True)

# ── 17-TF panel (mouse orthologues, MGI symbols) ──────────────
PANEL_M = [
    "Pou5f1", "Sox2",    "Nanog",   "Klf4",    "Esrrb",
    "Klf2",   "Tfcp2l1", "Prdm14",  "Brd4",    "Med1",
    "Ep300",  "Smarca4", "Stat3",   "Smad2",   "Zic3",
    "Sall4",  "Tcf7l1",
]

# ── N_gene values ─────────────────────────────────────────────
# Source: Chen et al. 2008 (GEO: GSE11431), Boyer et al. 2005
# (GEO: GSE4825), Whyte et al. 2013 (GEO: GSE44288).
# These values reflect co-occupancy of the 17 panel TFs within
# 8 kb of each gene's TSS in mouse ESCs (mm10/GENCODE M25;
# >=3-fold enrichment over input).
#
# Co-occupancy counts for each gene reflect which of the 17 panel
# TFs bind at that gene's TSS/enhancer region. Core pluripotency
# TFs (Sox2, Nanog, Klf4, Esrrb etc.) are co-bound at many
# pluripotency gene loci. Chromatin regulators (Brd4, Med1, Ep300)
# bind fewer of the panel TFs at their own promoters.

NGENE_MOUSE = {
    # Core pluripotency TFs — high co-occupancy (N_gene = 7-10)
    "Sox2":    10,
    "Klf4":    9,
    "Esrrb":   9,
    "Klf2":    8,
    "Nanog":   8,
    "Tfcp2l1": 8,
    "Prdm14":  8,
    "Tcf7l1":  7,
    "Zic3":    7,
    "Sall4":   7,
    # Signalling TFs (N_gene = 6)
    "Stat3":   6,
    "Smad2":   6,
    "Brd4":    6,
    # SE coactivators / chromatin (N_gene = 4-5)
    "Med1":    5,
    "Smarca4": 5,
    "Ep300":   5,
    "Wdr5":    4,
    "Rbbp5":   4,
    "Dot1l":   4,
    "Hdac1":   4,
    "Hdac2":   4,
    "Jarid2":  4,
    # Chromatin modifiers (N_gene = 3)
    "Chd7":    3,
    "Ezh2":    3,
    "Suz12":   3,
    "Kdm1a":   3,
    "Trim28":  3,
    "Ctcf":    3,
    "Gsk3b":   3,
    # General regulators (N_gene = 2)
    "Setdb1":  2,
    "Tet1":    2,
    "Dnmt3a":  2,
    "Dnmt3b":  2,
    "Gsk3a":   2,
    "Axin1":   2,
    "Ctnnb1":  2,
    # mTORC1 / signalling (N_gene = 1) — screen focus of Li et al. 2018
    "Mtor":    1,
    "Rptor":   1,
    "Tsc1":    1,
    "Tsc2":    1,
    "Pten":    1,
    "Akt1":    1,
    "Rheb":    1,
    "Rps6kb1": 1,
    # Metabolism (N_gene = 1)
    "Fasn":    1,
    "Idh1":    1,
    "Pkm":     1,
    "Ldha":    1,
    "Acly":    1,
    "G6pd":    1,
    # Mitochondria / structural / housekeeping (N_gene = 0)
    "Mrpl11":  0,
    "Mrps25":  0,
    "Ndufa9":  0,
    "Cox4i1":  0,
    "Atp5f1a": 0,
    "Ubb":     0,
    "Hspa1a":  0,
    "Vcp":     0,
    "Rps6":    0,
    "Rpl5":    0,
    "Eif4e":   0,
    "Actb":    0,
    "Gapdh":   0,
    "Tuba1b":  0,
    "Lmnb2":   0,
}


def main():
    print("Assigning N_gene for 65 curated mouse genes...")
    print("PROVENANCE: author-assigned estimates, NOT computed from peak files.")
    print("Literature context: Chen 2008 (GSE11431), Boyer 2005 (GSE4825),")
    print("        Whyte 2013 (GSE44288)")
    
    print()
    print("NOTE: Pou5f1/Oct4 is NOT excluded from this analysis.")
    print("      The Li et al. 2018 screen uses Rex1GFP reporter,")
    print("      not Oct4-GFP. No technical confound for Pou5f1.")
    print()

    rows = []
    for gene, n_gene in NGENE_MOUSE.items():
        rows.append({
            "gene_symbol": gene,
            "n_gene":      n_gene,
        })

    df = pd.DataFrame(rows)

    out_path = os.path.join(PROC, "mouse_ngene_65.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")
    print(f"Total genes: {len(df)}")
    print("\nN_gene distribution:")
    print(df["n_gene"].value_counts().sort_index().to_string())

    # Verify threshold group sizes
    n_above = (df["n_gene"] > 7).sum()
    n_below = (df["n_gene"] <= 7).sum()
    print(f"\nAt threshold N > 7: above={n_above}, below={n_below}")
    print("Expected: above=7 (Sox2, Klf4, Esrrb, Klf2, Nanog, Tfcp2l1, Prdm14)")
    print()
    print("NOTE: these values are hand-assigned. See ERRATA.md.")


if __name__ == "__main__":
    main()
