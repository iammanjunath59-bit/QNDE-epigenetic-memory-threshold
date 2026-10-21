#!/usr/bin/env python3
"""
11_ngene_from_real_peaks.py
===========================
Computes N_gene from REAL ChIP-seq peak files and re-tests the stability-
threshold prediction WITHOUT author-curated gene lists or author-assigned N.

Why this script exists
----------------------
Earlier N_gene tables (scripts 01/02) were typed in by hand and described as
derived from peak files. They were not. This script replaces them with a
fully computed, reproducible quantity:

    N_gene(g) = number of panel TFs with >= 1 ChIP-seq peak within +/- W bp
                of any annotated TSS of gene g.

Design choices made BEFORE seeing any result (commit this file to git before
running, so the pre-specification is verifiable by its timestamp):

  PRIMARY_WINDOW_KB   = 10        window half-width around each TSS
  NC_PRESPECIFIED     = 4         threshold tested: N_gene > 4
  GENE UNIVERSE       = every gene with a score in the screen file AND a
                        match in the GENCODE annotation (no curation)
  OUTLIERS            = none removed; rank-based statistics are primary
  PRIMARY STATISTIC   = Spearman rho (N_gene vs identity score), and the
                        threshold contrast (Cliff's delta, Mann-Whitney,
                        permutation p, seed 99)
  SPECIFICITY CONTROL = the same statistics for random same-size sets of
                        non-panel ENCODE TFs (gene-activity-matched null)
  Everything else (other windows, other thresholds, partial correlations,
  binned means) is EXPLORATORY and labelled as such in the report.

No sigmoid / empirical N_c fit is performed. The binned-means table lets you
see whether any threshold-like structure exists; do not report an N_c unless
the curve supports one.

Stages
------
  python 11_ngene_from_real_peaks.py download --species human   # needs internet
  python 11_ngene_from_real_peaks.py analyze  --species human   # offline
  python 11_ngene_from_real_peaks.py selftest                   # synthetic check

Honest limitations (also written into the report)
-------------------------------------------------
  * ENCODE H1-hESC will NOT contain all 17 panel TFs. The realised panel is
    whatever exists; if it is smaller than 17, the model's N_c = 4 is not
    directly comparable. The report states the realised panel size.
  * TSS-proximal binding misses distal enhancers (e.g. SOX2). N_gene is a
    proxy for cooperative co-occupancy at ONE enhancer, not a measurement of it.
  * Co-binding near the same TSS does not prove binding at the same enhancer.
  * Chen et al. 2008 (GSE11431) is MOUSE ESC data. It is not a human source.
"""

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ─────────────────────────────────────────────────────────────────────────
# PRE-SPECIFIED CONSTANTS
# ─────────────────────────────────────────────────────────────────────────
PRIMARY_WINDOW_KB = 10
SENSITIVITY_WINDOWS_KB = [2, 5, 10, 25, 50]
NC_PRESPECIFIED = 4
PERM_SEED = 99
N_PERM = 10000
N_NULL_PANELS = 500
N_BOOT = 1000

BASE = Path(__file__).resolve().parent
ENCODE = "https://www.encodeproject.org"

# (primary label, accepted ENCODE aliases). TCF7L1 is "TCF3" in the ESC literature;
# ENCODE's TCF3 is the unrelated bHLH factor E2A, so it is deliberately NOT aliased.
PANEL_HUMAN = [
    ("POU5F1", ["POU5F1", "OCT4"]), ("SOX2", ["SOX2"]), ("NANOG", ["NANOG"]),
    ("KLF4", ["KLF4"]), ("ESRRB", ["ESRRB"]), ("KLF2", ["KLF2"]),
    ("TFCP2L1", ["TFCP2L1", "TCFCP2L1"]), ("PRDM14", ["PRDM14"]),
    ("BRD4", ["BRD4"]), ("MED1", ["MED1"]), ("EP300", ["EP300", "P300"]),
    ("SMARCA4", ["SMARCA4", "BRG1"]), ("STAT3", ["STAT3"]), ("SMAD2", ["SMAD2"]),
    ("ZIC3", ["ZIC3"]), ("SALL4", ["SALL4"]), ("TCF7L1", ["TCF7L1"]),
]
PANEL_MOUSE = [(p.capitalize() if p != "POU5F1" else "Pou5f1", a) for p, a in PANEL_HUMAN]

SPECIES = {
    "human": dict(
        assembly="GRCh38", biosamples=["H1"],
        gtf_url="https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_44/"
                "gencode.v44.basic.annotation.gtf.gz",
        scores=BASE / "data" / "raw" / "rosen2024_scores.csv",
        id_col="NE_pluripotency_score", fit_col="E8_self_renewal_score",
        panel=PANEL_HUMAN),
    "mouse": dict(
        assembly="mm10", biosamples=["ES-E14", "ES-Bruce4"],
        gtf_url="https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M33/"
                "gencode.vM33.basic.annotation.gtf.gz",
        scores=BASE / "data" / "raw" / "li2018_scores.csv",
        id_col="identity_score", fit_col="fitness_score",
        panel=PANEL_MOUSE),
}

PEAK_PREFERENCE = ["optimal idr thresholded peaks", "conservative idr thresholded peaks",
                   "idr thresholded peaks", "replicated peaks", "peaks"]


def paths_for(species):
    return dict(
        peaks_dir=BASE / "data" / "raw" / f"encode_peaks_{species}",
        manifest=BASE / "data" / "raw" / f"peak_manifest_{species}.csv",
        gtf=BASE / "data" / "raw" / "annotation" / Path(SPECIES[species]["gtf_url"]).name,
        out_ngene=BASE / "data" / "processed" / f"{species}_ngene_realpeaks.csv",
        results=BASE / "results",
    )


# ─────────────────────────────────────────────────────────────────────────
# DOWNLOAD STAGE
# ─────────────────────────────────────────────────────────────────────────
def _session():
    import requests
    s = requests.Session()
    s.headers.update({"Accept": "application/json", "User-Agent": "ngene-pipeline/1.0"})
    return s


def _get_json(sess, url, params=None, tries=4):
    for k in range(tries):
        try:
            r = sess.get(url, params=params, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                print(f"  ! request failed: {url} ({e})")
                return None
            time.sleep(2 * (k + 1))
    return None


def _download(sess, url, dest, md5=None, tries=3):
    dest = Path(dest)
    if dest.exists() and (md5 is None or _md5(dest) == md5):
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for k in range(tries):
        try:
            with sess.get(url, stream=True, timeout=120, headers={"Accept": "*/*"}) as r:
                r.raise_for_status()
                with open(dest, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            if md5 is None or _md5(dest) == md5:
                return True
            print(f"  ! md5 mismatch for {dest.name}; retrying")
        except Exception as e:  # noqa: BLE001
            print(f"  ! download error ({e}); retry {k + 1}/{tries}")
            time.sleep(3)
    return False


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_experiments(sess, biosamples):
    """Return {experiment_accession: target_label} for released TF ChIP-seq."""
    variants = [
        {"assay_title": "TF ChIP-seq"},
        {"assay_term_name": "ChIP-seq", "target.investigated_as": "transcription factor"},
    ]
    found = {}
    for term in biosamples:
        for extra in variants:
            params = {"type": "Experiment", "biosample_ontology.term_name": term,
                      "status": "released", "format": "json", "limit": "all",
                      "field": ["accession", "target.label"]}
            params.update(extra)
            js = _get_json(sess, f"{ENCODE}/search/", params=params)
            hits = (js or {}).get("@graph", [])
            if hits:
                for h in hits:
                    lab = (h.get("target") or {}).get("label")
                    if lab:
                        found[h["accession"]] = lab
                print(f"  {term}: {len(hits)} experiments (query variant {list(extra)[0]})")
                break
    return found


def pick_peak_file(exp_json, assembly):
    cands = []
    for f in exp_json.get("files", []):
        if f.get("status") != "released" or f.get("assembly") != assembly:
            continue
        if not str(f.get("file_type", "")).startswith("bed"):
            continue
        ot = str(f.get("output_type", "")).lower()
        if ot in PEAK_PREFERENCE:
            cands.append((PEAK_PREFERENCE.index(ot), not f.get("preferred_default", False), f))
    if not cands:
        return None
    cands.sort(key=lambda t: (t[0], t[1]))
    return cands[0][2]


def stage_download(species, max_control_tfs=0):
    cfg, P = SPECIES[species], paths_for(species)
    sess = _session()
    print(f"[download] species={species} assembly={cfg['assembly']}")

    if not P["gtf"].exists():
        print(f"  downloading annotation: {cfg['gtf_url']}")
        if not _download(sess, cfg["gtf_url"], P["gtf"]):
            sys.exit("Annotation download failed. Download the GENCODE basic GTF manually "
                     f"to {P['gtf']} and re-run.")

    alias_to_primary = {a.upper(): prim for prim, al in cfg["panel"] for a in al}
    exps = discover_experiments(sess, cfg["biosamples"])
    if not exps:
        sys.exit("ENCODE search returned nothing. Check connectivity / biosample terms.")

    by_label = {}
    for acc, lab in exps.items():
        by_label.setdefault(lab, []).append(acc)

    rows = []
    n_ctrl = 0
    for lab in sorted(by_label):
        prim = alias_to_primary.get(lab.upper())
        role = "panel" if prim else "control"
        if role == "control":
            if max_control_tfs and n_ctrl >= max_control_tfs:
                continue
            n_ctrl += 1
        accs = by_label[lab][: (3 if role == "panel" else 2)]
        for acc in accs:
            ej = _get_json(sess, f"{ENCODE}/experiments/{acc}/", params={"format": "json"})
            if not ej:
                continue
            f = pick_peak_file(ej, cfg["assembly"])
            if not f:
                print(f"  - {lab} {acc}: no {cfg['assembly']} peak file; skipped")
                continue
            dest = P["peaks_dir"] / f"{prim or lab}__{acc}__{f['accession']}.bed.gz"
            ok = _download(sess, ENCODE + f["href"], dest, md5=f.get("md5sum"))
            print(f"  {'OK ' if ok else 'FAIL'} {role:7s} {lab:10s} {acc} {f['output_type']}")
            if ok:
                rows.append(dict(tf_label=prim or lab, role=role, experiment=acc,
                                 file=f["accession"], output_type=f["output_type"],
                                 md5=f.get("md5sum", ""), path=str(dest)))
            time.sleep(0.2)

    man = pd.DataFrame(rows)
    P["manifest"].parent.mkdir(parents=True, exist_ok=True)
    man.to_csv(P["manifest"], index=False)
    got = sorted(set(man.loc[man.role == "panel", "tf_label"])) if len(man) else []
    missing = [p for p, _ in cfg["panel"] if p not in got]
    print(f"\n[download] panel TFs available in ENCODE: {len(got)}/{len(cfg['panel'])}")
    print(f"  present: {got}\n  MISSING: {missing}")
    print(f"  control TFs downloaded: {man.loc[man.role == 'control', 'tf_label'].nunique() if len(man) else 0}")
    print(f"  manifest -> {P['manifest']}")


# ─────────────────────────────────────────────────────────────────────────
# ANALYSIS STAGE
# ─────────────────────────────────────────────────────────────────────────
_RX_NAME = re.compile(r'gene_name "([^"]+)"')


def load_tss(gtf_path):
    opener = gzip.open if str(gtf_path).endswith(".gz") else open
    rows = []
    with opener(gtf_path, "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] != "transcript":
                continue
            m = _RX_NAME.search(f[8])
            if not m:
                continue
            pos = int(f[3]) if f[6] == "+" else int(f[4])
            rows.append((m.group(1).upper(), f[0], pos))
    df = pd.DataFrame(rows, columns=["gene", "chrom", "pos"]).drop_duplicates()
    return df.reset_index(drop=True)


def build_index(peaks):
    idx = {}
    for chrom, g in peaks.groupby("chrom"):
        g = g.sort_values("start")
        idx[chrom] = (g["start"].to_numpy(), np.maximum.accumulate(g["end"].to_numpy()))
    return idx


def flag_tss(tss, index, w):
    """True where TSS +/- w overlaps any peak. cummax trick: a peak with start<=b
    and end>=a exists iff max(end over peaks with start<=b) >= a."""
    out = np.zeros(len(tss), dtype=bool)
    chroms = tss["chrom"].to_numpy()
    pos = tss["pos"].to_numpy()
    for chrom in np.unique(chroms):
        if chrom not in index:
            continue
        m = chroms == chrom
        starts, cmax = index[chrom]
        a, b = pos[m] - w, pos[m] + w
        i = np.searchsorted(starts, b, side="right") - 1
        ok = (i >= 0) & (cmax[np.clip(i, 0, None)] >= a)
        out[m] = ok
    return out


def read_peaks(path):
    df = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2],
                     names=["chrom", "start", "end"], compression="infer")
    return df


def bound_matrix(tss, manifest, w_bp):
    """genes x TFs boolean matrix (union over experiments of the same TF)."""
    genes = tss["gene"].to_numpy()
    cols, labels, roles, npk = {}, [], {}, {}
    for lab, g in manifest.groupby("tf_label"):
        flags = np.zeros(len(tss), dtype=bool)
        total = 0
        for p in g["path"]:
            pk = read_peaks(p)
            total += len(pk)
            flags |= flag_tss(tss, build_index(pk), w_bp)
        s = pd.Series(flags).groupby(genes).max()
        cols[lab], roles[lab], npk[lab] = s, g["role"].iloc[0], total
    B = pd.DataFrame(cols).fillna(False).astype(bool)
    return B, roles, npk


# ---- statistics --------------------------------------------------------
def cohens_d(a, b):
    sp = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / sp) if sp > 0 else float("nan")


def cliff_from_ranks(ranks, mask):
    na, nb = int(mask.sum()), int((~mask).sum())
    u = ranks[mask].sum() - na * (na + 1) / 2
    return float(2 * u / (na * nb) - 1)


def threshold_test(x, score, nc, seed=PERM_SEED, n_perm=N_PERM):
    mask = x > nc
    na, nb = int(mask.sum()), int((~mask).sum())
    if na < 10 or nb < 10:
        return dict(n_above=na, n_below=nb, note="group too small")
    a, b = score[mask], score[~mask]
    ranks = stats.rankdata(score)
    obs = ranks[mask].sum()
    rng = np.random.default_rng(seed)
    n = len(score)
    ge = sum(ranks[rng.permutation(n)[:na]].sum() >= obs for _ in range(n_perm))
    _, p_mw = stats.mannwhitneyu(a, b, alternative="greater")
    return dict(n_above=na, n_below=nb, cliffs_delta=cliff_from_ranks(ranks, mask),
                cohens_d=cohens_d(a, b), mannwhitney_p=float(p_mw),
                permutation_p=float((1 + ge) / (n_perm + 1)), n_perm=n_perm)


def spearman(x, y):
    if np.ptp(x) == 0:
        return float("nan"), float("nan")
    r, p = stats.spearmanr(x, y)
    return float(r), float(p)


def partial_spearman(x, y, z):
    rx, ry, rz = (stats.rankdata(v).astype(float) for v in (x, y, z))
    if np.ptp(rz) == 0:
        return float("nan"), float("nan")
    z0 = rz - rz.mean()

    def res(a):
        a0 = a - a.mean()
        return a0 - (a0 @ z0) / (z0 @ z0) * z0

    r = float(np.corrcoef(res(rx), res(ry))[0, 1])
    n = len(x)
    t = r * np.sqrt((n - 3) / max(1e-12, 1 - r * r))
    return r, float(2 * stats.t.sf(abs(t), n - 3))


def null_panels(B, ctrl_cols, k, ident, fit, nc, R=N_NULL_PANELS, seed=PERM_SEED):
    if len(ctrl_cols) < k + 5:
        return None
    rng = np.random.default_rng(seed)
    rid, rfi, cl = [], [], []
    ranks = stats.rankdata(ident)
    Bv = B[ctrl_cols].to_numpy()
    for _ in range(R):
        sel = rng.choice(len(ctrl_cols), size=k, replace=False)
        N = Bv[:, sel].sum(axis=1)
        rid.append(spearman(N, ident)[0])
        rfi.append(spearman(N, fit)[0])
        m = N > nc
        cl.append(cliff_from_ranks(ranks, m) if 10 <= m.sum() <= len(m) - 10 else np.nan)
    return dict(rho_identity=np.array(rid), rho_fitness=np.array(rfi), cliff=np.array(cl))


def emp_p(obs, null):
    null = null[~np.isnan(null)]
    return float((1 + (null >= obs).sum()) / (len(null) + 1)) if len(null) else float("nan")


def binned_means(N, score, seed=PERM_SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for n in range(int(N.max()) + 1):
        v = score[N == n]
        if len(v) < 5:
            continue
        bs = [rng.choice(v, len(v)).mean() for _ in range(N_BOOT)]
        rows.append(dict(N_gene=n, n_genes=len(v), mean_score=float(v.mean()),
                         ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5))))
    return pd.DataFrame(rows)


def jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def run_analysis(species, manifest_path, gtf_path, scores_path, id_col, fit_col,
                 out_dir, out_ngene, window_kb=PRIMARY_WINDOW_KB, nc=NC_PRESPECIFIED,
                 curated_path=None, old_ngene_path=None, panel_primary=None, quiet=False):
    log = (lambda *a: None) if quiet else print
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(manifest_path)
    if panel_primary is not None:
        manifest["role"] = np.where(manifest["tf_label"].isin(panel_primary), "panel", "control")
    panel_tfs = sorted(manifest.loc[manifest.role == "panel", "tf_label"].unique())
    ctrl_tfs = sorted(manifest.loc[manifest.role == "control", "tf_label"].unique())
    k = len(panel_tfs)
    if k == 0:
        raise SystemExit("No panel TFs in manifest; nothing to analyze.")
    log(f"[analyze] realised panel = {k} TFs: {panel_tfs}")
    log(f"[analyze] control TFs = {len(ctrl_tfs)}")

    tss = load_tss(gtf_path)
    sc = pd.read_csv(scores_path)
    sc["gene"] = sc["gene_symbol"].astype(str).str.upper().str.strip()
    sc = sc.dropna(subset=[id_col, fit_col]).drop_duplicates("gene")
    n_scored = len(sc)

    results = dict(species=species, realised_panel=panel_tfs, panel_size=k,
                   n_control_tfs=len(ctrl_tfs), primary_window_kb=window_kb,
                   nc_prespecified=nc, n_scored_genes=n_scored)
    if k < 17:
        results["warning_panel"] = (f"Realised panel has {k} TFs, not 17. N_gene scale differs from "
                                    "the manuscript; the N_c = 4 prediction is not directly comparable.")

    B, roles, npk = bound_matrix(tss, manifest, window_kb * 1000)
    genes_ok = sc[sc["gene"].isin(B.index)].copy()
    results["n_matched_genes"] = len(genes_ok)
    results["match_rate"] = len(genes_ok) / max(1, n_scored)
    log(f"[analyze] genes scored={n_scored} matched to annotation={len(genes_ok)} "
        f"({results['match_rate']:.1%})")
    B = B.loc[genes_ok["gene"]]
    ident = genes_ok[id_col].to_numpy(float)
    fit = genes_ok[fit_col].to_numpy(float)
    Pcols = [c for c in B.columns if c in panel_tfs]
    Ccols = [c for c in B.columns if c in ctrl_tfs]
    N = B[Pcols].sum(axis=1).to_numpy()
    A = B[Ccols].sum(axis=1).to_numpy() if Ccols else np.zeros(len(B))

    ng = pd.DataFrame({"gene_symbol": B.index, "n_gene": N, "activity_covariate": A})
    for c in Pcols:
        ng[c] = B[c].to_numpy().astype(int)
    Path(out_ngene).parent.mkdir(parents=True, exist_ok=True)
    ng.to_csv(out_ngene, index=False)
    results["n_gene_distribution"] = {int(i): int(v) for i, v in
                                      pd.Series(N).value_counts().sort_index().items()}

    # ---- PRIMARY (pre-specified) ----
    rho_i, p_i = spearman(N, ident)
    rho_f, p_f = spearman(N, fit)
    prim = dict(rho_identity=rho_i, p_identity=p_i, rho_fitness=rho_f, p_fitness=p_f,
                threshold_identity=threshold_test(N, ident, nc),
                threshold_fitness=threshold_test(N, fit, nc))
    log(f"[primary] Spearman identity rho={rho_i:+.3f} (p={p_i:.2e}); fitness rho={rho_f:+.3f} (p={p_f:.2e})")
    ti = prim["threshold_identity"]
    if "cliffs_delta" in ti:
        log(f"[primary] N>{nc}: n_above={ti['n_above']} Cliff's delta={ti['cliffs_delta']:+.3f} "
            f"perm p={ti['permutation_p']:.4f}")
    results["primary"] = prim

    # ---- SPECIFICITY NULL ----
    nul = null_panels(B, Ccols, k, ident, fit, nc)
    if nul is not None:
        results["specificity"] = dict(
            n_null_panels=N_NULL_PANELS,
            null_rho_identity_mean=float(np.nanmean(nul["rho_identity"])),
            null_rho_identity_p95=float(np.nanpercentile(nul["rho_identity"], 95)),
            emp_p_identity_rho=emp_p(rho_i, nul["rho_identity"]),
            emp_p_fitness_rho=emp_p(rho_f, nul["rho_fitness"]),
            emp_p_identity_cliff=emp_p(ti.get("cliffs_delta", np.nan), nul["cliff"]))
        log(f"[specificity] panel identity rho vs {N_NULL_PANELS} random control sets: "
            f"empirical p={results['specificity']['emp_p_identity_rho']:.4f}")
    else:
        results["specificity"] = dict(note="too few control TFs for a random-panel null")

    # ---- EXPLORATORY ----
    expl = {}
    if Ccols:
        expl["partial_spearman_identity_given_activity"] = partial_spearman(N, ident, A)
        expl["partial_spearman_fitness_given_activity"] = partial_spearman(N, fit, A)
        expl["spearman_activity_vs_identity"] = spearman(A, ident)
        expl["spearman_activity_vs_fitness"] = spearman(A, fit)
    sweep = []
    for t in range(0, max(1, k)):
        if (N > t).sum() < 10 or (N <= t).sum() < 10:
            continue
        r = stats.rankdata(ident)
        rf = stats.rankdata(fit)
        sweep.append(dict(threshold=t, n_above=int((N > t).sum()),
                          cliff_identity=cliff_from_ranks(r, N > t),
                          cliff_fitness=cliff_from_ranks(rf, N > t)))
    expl["threshold_sweep"] = sweep
    wsweep = []
    for w in SENSITIVITY_WINDOWS_KB:
        Bw, _, _ = bound_matrix(tss, manifest, w * 1000)
        Bw = Bw.reindex(genes_ok["gene"]).fillna(False)
        Nw = Bw[[c for c in Bw.columns if c in panel_tfs]].sum(axis=1).to_numpy()
        ri, pi = spearman(Nw, ident)
        rf_, pf = spearman(Nw, fit)
        wsweep.append(dict(window_kb=w, rho_identity=ri, p_identity=pi, rho_fitness=rf_, p_fitness=pf))
    expl["window_sensitivity"] = wsweep
    bm_i = binned_means(N, ident)
    bm_i.to_csv(out_dir / f"binned_means_identity_{species}.csv", index=False)
    results["exploratory"] = expl

    # ---- COMPARISONS WITH CURATED / HAND-ENTERED VALUES ----
    if curated_path and Path(curated_path).exists():
        cur = pd.read_csv(curated_path)
        cur["gene"] = cur["gene_symbol"].astype(str).str.upper()
        mask = pd.Series(B.index).isin(cur["gene"]).to_numpy()
        if mask.sum() >= 20:
            ri, pi = spearman(N[mask], ident[mask])
            rf_, pf = spearman(N[mask], fit[mask])
            results["curated_subset_with_computed_N"] = dict(
                n=int(mask.sum()), rho_identity=ri, p_identity=pi, rho_fitness=rf_, p_fitness=pf,
                note="Same genes as the curated panel, but N_gene computed from real peaks.")
    if old_ngene_path and Path(old_ngene_path).exists():
        old = pd.read_csv(old_ngene_path)
        old["gene"] = old["gene_symbol"].astype(str).str.upper()
        mrg = old.merge(ng.assign(gene=ng["gene_symbol"].str.upper())[["gene", "n_gene"]],
                        on="gene", suffixes=("_handentered", "_computed"))
        if len(mrg) >= 10:
            r, p = spearman(mrg["n_gene_handentered"].to_numpy(), mrg["n_gene_computed"].to_numpy())
            results["handentered_vs_computed"] = dict(n=len(mrg), spearman_rho=r, p=p)
            mrg.to_csv(out_dir / f"handentered_vs_computed_{species}.csv", index=False)
            log(f"[comparison] hand-entered vs computed N_gene: rho={r:+.3f} (n={len(mrg)})")

    with open(out_dir / f"realpeaks_results_{species}.json", "w") as fh:
        json.dump(results, fh, indent=2, default=jsonable)
    write_report(results, out_dir / f"realpeaks_report_{species}.md")
    log(f"[analyze] wrote {out_dir / f'realpeaks_results_{species}.json'} and report")
    return results


def write_report(R, path):
    pr, sp = R["primary"], R.get("specificity", {})
    ti = pr["threshold_identity"]
    L = [f"# Real-peak N_gene analysis ({R['species']})", "",
         "Generated by 11_ngene_from_real_peaks.py. N_gene is COMPUTED from ChIP-seq peaks.", "",
         f"- Realised panel: **{R['panel_size']} TFs** ({', '.join(R['realised_panel'])})",
         f"- Control TFs for the null: {R['n_control_tfs']}",
         f"- Genes scored: {R['n_scored_genes']}; matched to annotation: {R['n_matched_genes']} "
         f"({R['match_rate']:.1%})",
         f"- Pre-specified: window +/-{R['primary_window_kb']} kb, threshold N > {R['nc_prespecified']}, "
         "no outlier removal, no gene curation", ""]
    if "warning_panel" in R:
        L += [f"> **WARNING:** {R['warning_panel']}", ""]
    L += ["## Primary (pre-specified)", "",
          f"- Spearman, N_gene vs identity: rho = {pr['rho_identity']:+.3f} (p = {pr['p_identity']:.2e})",
          f"- Spearman, N_gene vs fitness: rho = {pr['rho_fitness']:+.3f} (p = {pr['p_fitness']:.2e})"]
    if "cliffs_delta" in ti:
        L += [f"- Threshold N > {R['nc_prespecified']} (identity): n_above = {ti['n_above']}, "
              f"Cliff's delta = {ti['cliffs_delta']:+.3f}, Cohen's d = {ti['cohens_d']:+.3f}, "
              f"Mann-Whitney p = {ti['mannwhitney_p']:.2e}, permutation p = {ti['permutation_p']:.4f}"]
    else:
        L += [f"- Threshold test not run: {ti.get('note')}"]
    L += ["", "## Specificity (random same-size control TF sets)", ""]
    if "emp_p_identity_rho" in sp:
        L += [f"- Null mean rho (identity): {sp['null_rho_identity_mean']:+.3f}; 95th pct: "
              f"{sp['null_rho_identity_p95']:+.3f}",
              f"- Empirical p, panel identity rho vs null: {sp['emp_p_identity_rho']:.4f}",
              f"- Empirical p, panel fitness rho vs null: {sp['emp_p_fitness_rho']:.4f}"]
    else:
        L += [f"- {sp.get('note')}"]
    ex = R.get("exploratory", {})
    L += ["", "## Exploratory (not pre-specified; do not headline)", ""]
    for key in ("partial_spearman_identity_given_activity", "partial_spearman_fitness_given_activity"):
        if key in ex:
            L.append(f"- {key}: rho = {ex[key][0]:+.3f} (p = {ex[key][1]:.2e})")
    L += ["", "| window kb | rho identity | p | rho fitness | p |", "|---|---|---|---|---|"]
    for w in ex.get("window_sensitivity", []):
        L.append(f"| {w['window_kb']} | {w['rho_identity']:+.3f} | {w['p_identity']:.1e} | "
                 f"{w['rho_fitness']:+.3f} | {w['p_fitness']:.1e} |")
    L += ["", "| threshold | n above | Cliff identity | Cliff fitness |", "|---|---|---|---|"]
    for t in ex.get("threshold_sweep", []):
        L.append(f"| N > {t['threshold']} | {t['n_above']} | {t['cliff_identity']:+.3f} | "
                 f"{t['cliff_fitness']:+.3f} |")
    for key in ("curated_subset_with_computed_N", "handentered_vs_computed"):
        if key in R:
            L += ["", f"## {key}", "", "```", json.dumps(R[key], indent=2, default=jsonable), "```"]
    L += ["", "## How to read this", "",
          "- Report the primary results exactly as computed, including null or negative results.",
          "- Only claim specificity if the panel clearly exceeds the random-set null.",
          "- If the realised panel is below 17 TFs, state that and do not compare N_c = 4 directly.",
          "- No empirical N_c is estimated here; see binned_means_identity_*.csv for the raw shape."]
    Path(path).write_text("\n".join(L), encoding="utf-8")


def stage_analyze(species, args):
    cfg, P = SPECIES[species], paths_for(species)
    for need in ("manifest", "gtf"):
        if not P[need].exists():
            sys.exit(f"Missing {P[need]}. Run the download stage first.")
    scores = Path(args.scores) if args.scores else cfg["scores"]
    if species == "mouse":
        n = len(pd.read_csv(scores))
        if n < 500:
            print(f"! WARNING: {scores.name} has only {n} genes (an author-curated subset). "
                  "Use full-screen scores from GSE107060 for an unbiased mouse test.")
    return run_analysis(species, P["manifest"], P["gtf"], scores, cfg["id_col"], cfg["fit_col"],
                        P["results"], P["out_ngene"], window_kb=args.window_kb, nc=args.nc,
                        curated_path=args.curated, old_ngene_path=args.old_ngene)


# ─────────────────────────────────────────────────────────────────────────
# SELF-TEST (synthetic data; checks code mechanics only — NOT a result)
# ─────────────────────────────────────────────────────────────────────────
def make_synthetic(tmp, planted, seed=1, n_genes=3000, n_panel=8, n_ctrl=20):
    rng = np.random.default_rng(seed)
    tmp = Path(tmp)
    (tmp / "peaks").mkdir(parents=True, exist_ok=True)
    pos = 1_000_000 + 100_000 * np.arange(n_genes)
    names = [f"G{i}" for i in range(n_genes)]
    with open(tmp / "syn.gtf", "w") as fh:
        for nm, p in zip(names, pos):
            fh.write(f'chr1\tsyn\ttranscript\t{p}\t{p + 1000}\t.\t+\t.\tgene_name "{nm}";\n')
    z = rng.uniform(0, 1, n_genes)
    panel = ["POU5F1", "SOX2", "NANOG", "KLF4", "ESRRB", "KLF2", "EP300", "STAT3"][:n_panel]
    ctrl = [f"CTRL{i:02d}" for i in range(n_ctrl)]
    rows = []
    for lab in panel + ctrl:
        is_p = lab in panel
        prob = (0.08 + (0.6 * z if planted else 0.0)) if is_p else np.full(n_genes, 0.2)
        bound = rng.uniform(0, 1, n_genes) < prob
        starts = pos[bound] - rng.integers(-500, 500, bound.sum()) - 200
        far = rng.integers(0, 2_000_000_000, 2000)  # background peaks far from any TSS window
        s = np.concatenate([starts, far + 400_000_000])
        df = pd.DataFrame({"chrom": "chr1", "start": s, "end": s + 400})
        pth = tmp / "peaks" / f"{lab}.bed.gz"
        df.to_csv(pth, sep="\t", header=False, index=False, compression="gzip")
        rows.append(dict(tf_label=lab, role="panel" if is_p else "control", path=str(pth)))
    pd.DataFrame(rows).to_csv(tmp / "manifest.csv", index=False)
    ident = (2.0 * z if planted else 0.0) + rng.normal(0, 1, n_genes)
    fit = rng.normal(0, 1, n_genes)
    pd.DataFrame({"gene_symbol": names, "identity": ident, "fitness": fit}).to_csv(
        tmp / "scores.csv", index=False)
    return tmp


def stage_selftest():
    global N_PERM, N_NULL_PANELS
    N_PERM, N_NULL_PANELS = 2000, 200
    ok = True
    for planted in (True, False):
        with tempfile.TemporaryDirectory() as td:
            make_synthetic(td, planted)
            R = run_analysis("synthetic", Path(td) / "manifest.csv", Path(td) / "syn.gtf",
                             Path(td) / "scores.csv", "identity", "fitness", Path(td) / "out",
                             Path(td) / "ngene.csv", window_kb=10, nc=2, quiet=True)
        pr, sp = R["primary"], R["specificity"]
        rho, pe = pr["rho_identity"], sp["emp_p_identity_rho"]
        rf = pr["rho_fitness"]
        if planted:
            good = rho > 0.2 and pe < 0.02 and abs(rf) < 0.08
        else:
            good = abs(rho) < 0.07 and pe > 0.02 and abs(rf) < 0.08
        print(f"selftest planted={planted!s:5s}: rho_identity={rho:+.3f} rho_fitness={rf:+.3f} "
              f"emp_p={pe:.3f}  -> {'PASS' if good else 'FAIL'}")
        ok &= good
    print("SELFTEST", "PASSED" if ok else "FAILED", "(mechanics only; says nothing about biology)")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--species", choices=SPECIES, required=True)
    d.add_argument("--max-control-tfs", type=int, default=0, help="0 = all available")
    a = sub.add_parser("analyze")
    a.add_argument("--species", choices=SPECIES, required=True)
    a.add_argument("--scores", help="override path to the screen scores CSV")
    a.add_argument("--window-kb", type=int, default=PRIMARY_WINDOW_KB)
    a.add_argument("--nc", type=int, default=NC_PRESPECIFIED)
    a.add_argument("--curated", help="CSV with gene_symbol: the old curated list (comparison only)")
    a.add_argument("--old-ngene", help="CSV with gene_symbol,n_gene: the hand-entered table")
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "download":
        stage_download(args.species, args.max_control_tfs)
    elif args.cmd == "analyze":
        stage_analyze(args.species, args)
    else:
        stage_selftest()


if __name__ == "__main__":
    main()
