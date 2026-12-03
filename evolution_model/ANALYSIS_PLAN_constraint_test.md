# Analysis plan: per site conservation versus cluster size (DRAFT for approval, written before any data is seen)

Status: final draft with amendments, 3 Dec 2026. Once approved, commit to the GitHub repo BEFORE downloading data, so the commit time proves the plan came first.

## 1. Question and the two competing predictions

Script 25 computes, for clusters of n sites of one TF inside one nucleosome length window, how strongly selection protects each site.

| Model | Fitness of n sites | Predicted most conserved cluster size |
|---|---|---|
| Cooperative (nucleosome mediated, this paper) | uptime from the kinetic chain | interior maximum at n = n50 (7 for a = 2, 4 for a = 5; same for Ns = 10, 100, 1000) |
| Independent sites (no cooperativity, saturating) | 1 - (1 - q)^n, same n50 | n = 1, then falling monotonically |

H_coop: per site excess conservation is higher at some n >= 2 than at n = 1.
H_indep: per site excess conservation is highest at n = 1 and falls with n.

Secondary (exploratory, weaker): the most conserved n is larger for weak motif matches than for strong ones.

## 2. Data (each item verified on 3 Dec 2026 unless marked)

| Data | Source | Verified |
|---|---|---|
| Conservation | UCSC dm6 phyloP27way, file dm6.phyloP27way.wigFix.gz (225 MB; 26 genomes aligned to dm6, PHAST phyloP) | yes, directory listing and README read |
| Genome | UCSC dm6 bigZips, dm6.fa.gz (43 MB, soft masked: repeats lower case) | yes |
| Motifs | JASPAR 2024 CORE insects non redundant, MEME format txt (jaspar2024.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_insects_non-redundant_pfms_meme.txt) | yes, download page read |
| ChIP peaks, GAF (Trl) | ENCODE ENCSR155JVI: Trl ChIP-seq, embryos 8 to 16 h, Kevin White lab, modENCODE, 3 replicates | experiment page yes; peak FILE accession NOT yet seen |
| ChIP peaks, other TFs | ENCODE Drosophila TF ChIP-seq experiments whose target matches a JASPAR insect motif | NOT verified; the script will list them and stop for you to check |

## 3. Fixed choices

1. Window: peak summit +-73 bp (147 bp, one nucleosome length; Mirny 2010 requires sites within one nucleosome). Summit from narrowPeak column 10.
2. Motif matches: PWM log odds against dm6 base composition, p < 1e-4, both strands, overlapping matches merged by keeping the best.
3. Exclusions: matches overlapping soft masked repeats; motifs whose consensus is a simple repeat (any 1 or 2 base unit repeated) are excluded from the PRIMARY set and reported separately (this excludes GAF from the primary set).
4. n = number of retained matches of that TF in the window.
5. Per site excess conservation = mean phyloP over the match positions minus mean phyloP over the non match, non masked positions within summit +-250 bp.
6. Bins of n: 1, 2, 3, 4, 5, 6, >=7. Bins with fewer than 30 matches are dropped.
7. Primary test per TF: D = mean excess in clusters with n = 2 or 3, minus mean excess in clusters with n = 1. Bootstrap over peaks (2000 resamples). H_coop supported for that TF if P(D > 0) >= 0.95. Both groups need at least 30 matches.
8. Primary test across TFs: count of TFs supporting H_coop, binomial test against 0.05.
   Why n = 2 or 3: script 25 predicts higher conservation at n = 2 and 3 than at n = 1 under the cooperative model for both a = 2 (n50 = 7) and a = 5 (n50 = 4), and lower under the independent model.
9. Secondary: within each TF split matches into score tertiles; sign test across TFs that the most conserved bin is at larger n for the weakest tertile.

## Amendments (all made on 3 Dec 2026, during the synthetic self test, before any real data was downloaded)

1. Pseudocount 0.01 added to every motif probability, then rows renormalised (the draft did not state it).
2. If a TF has several ENCODE experiments, the one with the most peaks is used; the others are not analysed.
3. The draft decision rule (largest bin at n >= 2 beats n = 1) was badly calibrated: with six bins competing against one, it passes about 6 times in 7 under no signal. Replaced by the one sided contrast in rule 7. The self test checks calibration: 2 of 40 null data sets passed, as expected for a 5% rule.
4. Secondary analyses (score tertiles, windows +-100 and +-50 bp, GC tertiles) use the same contrast.

## 4. Controls

- Shuffled PWM (columns permuted, same information content): excess should be about zero and flat in n.
- Results also reported within window GC content tertiles.
- Same analysis with the window at +-100 and +-50 bp (sensitivity, not primary).

## 5. Known biases, stated in advance

- Ascertainment works AGAINST H_coop: a ChIP peak with a single match probably needs a strong, functional site, which inflates conservation at n = 1.
- Heterotypic cooperativity: other TFs also displace nucleosomes, so a homotypic count understates the real cluster. A secondary analysis counting matches of all JASPAR insect motifs is exploratory only.
- phyloP in embryonic enhancers of a ChIP dataset from one stage; conservation reflects all functions of the site.
- A null result is reported as a null result.

## 6. What would change the paper

- H_coop supported across TFs: the paper reports a data result consistent with nucleosome mediated cooperativity.
- H_indep pattern: the paper reports that the data do not support the cooperative prediction, and the theory stays a hypothesis.
- Uninterpretable (controls fail, too few TFs): reported as a limitation, theory only paper.
