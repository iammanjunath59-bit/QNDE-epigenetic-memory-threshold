# Errata and provenance notes

Corrected after a review of the project history. Please read before reusing any result.

## 1. Provenance of N_gene (scripts 01 and 02)
- The tables `data/processed/human_ngene_112.csv` and `mouse_ngene_65.csv` are
  **author-assigned estimates**. They were not computed from ChIP-seq peak files.
- Earlier docstrings and README text said they came from peak intersection
  (BEDTools, +/-8 kb, >=3-fold enrichment). That procedure was never run. The
  scripts originally read target-gene tables (`data/raw/chip_target_lists/`)
  that never existed; when they printed all zeros, the values were replaced with
  hard-coded dictionaries. The mouse dictionary was re-entered so that the analysis
  reproduced earlier summary statistics.
- Chen et al. 2008 (GSE11431) is a **mouse** ESC dataset, not human H1.

## 2. Real-peak re-analysis (script 11, human)
Pre-specified: +/-10 kb window, threshold N > 4, all genes in the screen, no outlier
removal, rank-based statistics, random-control-TF null.
- ENCODE H1 provided only 3 of the 17 panel TFs (EP300, NANOG, POU5F1); N_gene
  therefore ranges 0-3 and the N > 4 test could not be run.
- 17,948 of 20,110 scored genes matched the annotation.
- N_gene vs identity: Spearman rho = +0.004 (p = 0.58); vs fitness: rho = -0.005.
  Windows 2-50 kb: |rho| < 0.01. Panel vs 500 random control sets: empirical p = 0.19.
- On the 95 previously curated genes with computed N_gene: rho = +0.076 (p = 0.46).
- Hand-assigned vs computed N_gene (n = 95): Spearman rho = -0.03.
This is a limited test (TSS-proximal binding of 3 factors; distal enhancers are
missed), so it neither confirms nor refutes the model. It does mean the earlier
genome-scale validation cannot be relied on.

## 3. Human empirical N_c
The sigmoid fit to the real screen data does not converge (e.g. N_c = 11.9 +/- 224).
`params/model_params.json` stores NC_FIT_H = 4.72, which is not a fit to these data.
The "observed" cross-species ratio 1.71 +/- 0.20 and the "6.3% agreement" depend on it
and should not be cited as empirical.

## 4. Other items to treat as unverified
- ENCODE negative control: earlier runs gave inconsistent results (fitness r = +0.175
  with 63 files; -0.007 with 58). Not reconciled.
- Outlier exclusion (METTL3, METTL14, CARM1) was described as pre-specified; it was
  not demonstrably so.
- Figure scripts in earlier versions used simulated data matched to reported statistics.

## What is unaffected
The analytic derivation, the g-independent ratio prediction (1.82, a prediction only),
the Gillespie simulations and the information-theoretic interpretation.
