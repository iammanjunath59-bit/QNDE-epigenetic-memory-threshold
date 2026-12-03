#!/usr/bin/env python3
"""
26_constraint_test.py  Per site conservation versus cluster size, as fixed in ANALYSIS_PLAN_constraint_test.md.

Stages (run in this order on your own computer; only numpy and pandas are needed):
  python 26_constraint_test.py selftest            synthetic data, planted signals, must pass before real data
  python 26_constraint_test.py resolve             asks ENCODE which Drosophila TF ChIP-seq experiments and peak files exist,
                                                   writes data/encode_experiments.tsv and STOPS. Send me the printed table.
  python 26_constraint_test.py download            genome, phyloP, JASPAR, and the peak files listed in encode_experiments.tsv
  python 26_constraint_test.py analyze             writes results/constraint_test_report.md and CSV files

Nothing here is tuned after seeing data: every threshold below is the one in the plan.
"""
import sys, os, gzip, io, json, re, time, urllib.request, itertools
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"; RES = HERE / "results"

# ---------------------------------------------------------------- fixed analysis choices (from the plan)
HALF_WIN = 73          # summit +- 73 bp = 147 bp window
BASE_HALF = 250        # local baseline: summit +- 250 bp, non match, non masked positions
P_THRESH = 1e-4        # motif match p value
PSEUDO = 0.01          # pseudocount added to each motif probability before renormalising
BINS = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 10 ** 9)]
BIN_LABELS = ["1", "2", "3", "4", "5", "6", ">=7"]
MIN_PER_BIN = 30
N_BOOT = 2000
SUPPORT = 0.95
SENS_HALF_WINS = (100, 50)
SEED = 20261203

URLS = {
    "genome": "https://hgdownload.soe.ucsc.edu/goldenPath/dm6/bigZips/dm6.fa.gz",
    "phylop": "https://hgdownload.soe.ucsc.edu/goldenPath/dm6/phyloP27way/dm6.phyloP27way.wigFix.gz",
    "jaspar": "https://jaspar2024.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_insects_non-redundant_pfms_meme.txt",
}
ENCODE = "https://www.encodeproject.org"

# ---------------------------------------------------------------- readers
def read_fasta_gz(path):
    seqs, name, buf = {}, None, []
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith(">"):
                if name: seqs[name] = "".join(buf)
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line.strip())
    if name: seqs[name] = "".join(buf)
    return seqs

def read_wigfix_gz(path, chrom_len, needed=None):
    """fixedStep wiggle -> {chrom: float16 array, NaN where no score}. needed: optional set of chroms."""
    out = {c: np.full(L, np.nan, dtype=np.float16) for c, L in chrom_len.items() if needed is None or c in needed}
    chrom, pos, step, vals = None, 0, 1, []
    def flush():
        if chrom in out and vals:
            v = np.array(vals, dtype=np.float32); idx = pos + step * np.arange(len(v))
            ok = idx < len(out[chrom]); out[chrom][idx[ok]] = v[ok]
    with gzip.open(path, "rt") as f:
        for line in f:
            if line[0] == "f":
                flush(); kv = dict(x.split("=") for x in line.split()[1:])
                chrom, pos, step, vals = kv["chrom"], int(kv["start"]) - 1, int(kv.get("step", 1)), []
            else:
                vals.append(float(line))
    flush()
    return out

def read_meme(path):
    motifs, cur, rows, w = [], None, [], None
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith("MOTIF"):
                if cur and rows: motifs.append((cur[0], cur[1], np.array(rows, float)))
                parts = s.split(); cur = (parts[1], parts[2] if len(parts) > 2 else parts[1]); rows, w = [], None
            elif s.startswith("letter-probability"):
                m = re.search(r"w=\s*(\d+)", s); w = int(m.group(1))
            elif cur and w and len(rows) < w and s and (s[0].isdigit() or s[0] == "."):
                rows.append([float(x) for x in s.split()[:4]])
    if cur and rows: motifs.append((cur[0], cur[1], np.array(rows, float)))
    return motifs   # list of (matrix_id, name, w x 4 probs in A C G T order)

def read_narrowpeak(path):
    op = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with op(path, "rt") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 10: raise ValueError(f"{path}: expected narrowPeak with 10 columns, found {len(p)}")
            rows.append((p[0], int(p[1]), int(p[2]), float(p[6]), int(p[9])))
    df = pd.DataFrame(rows, columns=["chrom", "start", "end", "signal", "summit_off"])
    df["summit"] = np.where(df.summit_off >= 0, df.start + df.summit_off, (df.start + df.end) // 2)
    return df

# ---------------------------------------------------------------- motif scanning
LUT = np.full(256, 4, dtype=np.int8)
for i, ch in enumerate("ACGT"): LUT[ord(ch)] = i; LUT[ord(ch.lower())] = i

def log_odds(probs, bg):
    p = probs + PSEUDO; p = p / p.sum(1, keepdims=True); return np.log2(p / bg[None, :])

def score_threshold(lo, bg, p=P_THRESH, res=0.01):
    """Exact score distribution under the background (scores rounded to res), returns smallest score with P(S >= t) <= p."""
    ints = np.round(lo / res).astype(int); lo_min = ints.min(1); width = (ints.max(1) - lo_min)
    dist = np.array([1.0]); offset = 0
    for j in range(len(ints)):
        col = np.zeros(width[j] + 1)
        for b in range(4): col[ints[j, b] - lo_min[j]] += bg[b]
        dist = np.convolve(dist, col); offset += lo_min[j]
    tail = np.cumsum(dist[::-1])[::-1]
    k = int(np.argmax(tail <= p)) if (tail <= p).any() else len(dist) - 1
    return (k + offset) * res

def is_simple_repeat(probs):
    cons = "".join("ACGT"[i] for i in probs.argmax(1))
    return any(cons == (cons[:k] * len(cons))[:len(cons)] for k in (1, 2)), cons

def scan(seq_codes, lo, thr):
    """Return list of (start, end, score) of non overlapping matches on either strand (best kept)."""
    w = lo.shape[0]; L = len(seq_codes)
    if L < w: return []
    rc = lo[::-1, ::-1]
    idx = np.lib.stride_tricks.sliding_window_view(seq_codes, w)
    valid = (idx < 4).all(1); safe = np.where(idx < 4, idx, 0)
    cols = np.arange(w)[None, :]
    f = lo[cols, safe].sum(1); r = rc[cols, safe].sum(1)
    sc = np.where(valid, np.maximum(f, r), -np.inf)
    cand = np.where(sc >= thr)[0]
    order = cand[np.argsort(-sc[cand])]; taken = np.zeros(L, bool); hits = []
    for s in order:
        if not taken[s:s + w].any(): taken[s:s + w] = True; hits.append((int(s), int(s + w), float(sc[s])))
    return sorted(hits)

# ---------------------------------------------------------------- core analysis for one TF
def per_match_table(peaks, genome, phylop, lo, thr, half_win=HALF_WIN):
    rows = []
    for pid, pk in enumerate(peaks.itertuples(index=False)):
        chrom = pk.chrom
        if chrom not in genome or chrom not in phylop: continue
        s0, s1 = pk.summit - half_win, pk.summit + half_win + 1
        b0, b1 = pk.summit - BASE_HALF, pk.summit + BASE_HALF + 1
        if s0 < 0 or b0 < 0 or b1 > len(genome[chrom]): continue
        win = genome[chrom][s0:s1]; codes = LUT[np.frombuffer(win.encode(), dtype=np.uint8)]
        wb = np.frombuffer(win.encode(), dtype=np.uint8); masked = wb >= 97          # lower case = soft masked repeat
        hits = [h for h in scan(codes, lo, thr) if not masked[h[0]:h[1]].any()]
        if not hits: continue
        base_mask = np.frombuffer(genome[chrom][b0:b1].encode(), dtype=np.uint8) >= 97
        cons = phylop[chrom][b0:b1].astype(np.float32)
        is_match = np.zeros(b1 - b0, bool)
        for h in hits: is_match[h[0] + (s0 - b0):h[1] + (s0 - b0)] = True
        bl = cons[(~is_match) & (~base_mask)]; bl = bl[~np.isnan(bl)]
        if len(bl) < 50: continue
        base = float(bl.mean()); gc = float(np.isin(wb, (67, 71, 99, 103)).mean())
        for h in hits:
            v = cons[h[0] + (s0 - b0):h[1] + (s0 - b0)]
            if np.isnan(v).mean() > 0.5: continue
            rows.append(dict(peak=pid, n=len(hits), score=h[2], excess=float(np.nanmean(v)) - base, gc=gc))
    return pd.DataFrame(rows)

def bin_of(n):
    for lab, (a, b) in zip(BIN_LABELS, BINS):
        if a <= n <= b: return lab
    return None

def bootstrap_test(tab, rng):
    """Plan amendment 2 (made during the self test, before any real data): one sided contrast
       D = mean excess in clusters with n in {2,3}  minus  mean excess in clusters with n = 1.
       Returns P(D > 0) over bootstrap resamples of peaks (calibrated: about 5% of null TFs reach 0.95)."""
    tab = tab.copy(); tab["bin"] = tab.n.map(bin_of)
    counts = tab.groupby("bin").size(); keep = [b for b in BIN_LABELS if counts.get(b, 0) >= MIN_PER_BIN]
    obs = tab[tab.bin.isin(keep)].groupby("bin").excess.mean().to_dict()
    g1 = tab.n == 1; g23 = tab.n.isin([2, 3])
    if g1.sum() < MIN_PER_BIN or g23.sum() < MIN_PER_BIN: return None, keep, obs
    peaks, pidx = np.unique(tab.peak.values, return_inverse=True); P = len(peaks)
    S = np.zeros((P, 2)); C = np.zeros((P, 2))
    np.add.at(S[:, 0], pidx[g1.values], tab.excess.values[g1.values]); np.add.at(C[:, 0], pidx[g1.values], 1)
    np.add.at(S[:, 1], pidx[g23.values], tab.excess.values[g23.values]); np.add.at(C[:, 1], pidx[g23.values], 1)
    wins, done = 0, 0
    while done < N_BOOT:
        b = min(200, N_BOOT - done)
        W = np.stack([np.bincount(rng.integers(0, P, P), minlength=P) for _ in range(b)]).astype(float)
        s, c = W @ S, W @ C
        with np.errstate(invalid="ignore", divide="ignore"): D = s[:, 1] / c[:, 1] - s[:, 0] / c[:, 0]
        wins += int(np.nansum(D > 0)); done += b
    return wins / N_BOOT, keep, obs

def shuffled(probs, rng):
    return probs[rng.permutation(len(probs))]

# ---------------------------------------------------------------- stages
def get_json(url):
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "constraint-test/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r: return json.loads(r.read().decode())

def resolve():
    DATA.mkdir(exist_ok=True)
    queries = [
        f"{ENCODE}/search/?type=Experiment&assay_title=TF+ChIP-seq&replicates.library.biosample.donor.organism.scientific_name=Drosophila+melanogaster&status=released&format=json&limit=all",
        f"{ENCODE}/search/?type=Experiment&assay_title=TF+ChIP-seq&organism.scientific_name=Drosophila+melanogaster&status=released&format=json&limit=all",
    ]
    exps = None
    for q in queries:
        try:
            d = get_json(q); g = d.get("@graph", [])
            print(f"query returned {len(g)} experiments: {q}")
            if g: exps = g; break
        except Exception as e:
            print(f"query failed ({e}): {q}")
    if not exps:
        print("STOP: no experiments returned. Send me this output."); return
    motifs = {}
    if (DATA / "jaspar.meme").exists():
        for mid, name, pr in read_meme(DATA / "jaspar.meme"): motifs.setdefault(name.lower(), mid)
    rows = []
    for e in exps:
        acc = e.get("accession"); tgt = e.get("target")
        label = tgt.get("label") if isinstance(tgt, dict) else (str(tgt).strip("/").split("/")[-1].split("-")[0] if tgt else None)
        try: full = get_json(f"{ENCODE}/experiments/{acc}/?format=json")
        except Exception as ex: print(f"  {acc}: could not fetch ({ex})"); continue
        files = full.get("files", [])
        pk = [f for f in files if isinstance(f, dict) and "IDR thresholded peaks" in str(f.get("output_type", ""))
              and str(f.get("assembly", "")) == "dm6" and f.get("status") == "released" and str(f.get("file_format", "")) == "bed"]
        def rank(f): return (0 if f.get("output_type") == "optimal IDR thresholded peaks" else 1)
        pk = sorted(pk, key=rank)
        organism = str(full.get("replicates", [{}])[0].get("library", {}).get("biosample", {}).get("organism", {}).get("scientific_name", "")) if full.get("replicates") else ""
        rows.append(dict(experiment=acc, target=label, biosample=full.get("biosample_summary", ""), organism=organism,
                         peak_file=pk[0].get("accession") if pk else "", output_type=pk[0].get("output_type") if pk else "",
                         href=pk[0].get("href") if pk else "", jaspar_match=motifs.get(str(label).lower(), "")))
        time.sleep(0.2)
    df = pd.DataFrame(rows); df.to_csv(DATA / "encode_experiments.tsv", sep="\t", index=False)
    print(df.to_string(index=False, max_colwidth=40))
    print(f"\n{len(df)} experiments; with dm6 IDR peaks: {(df.peak_file != '').sum()}; with a JASPAR name match: {(df.jaspar_match != '').sum()}")
    print("STOP HERE. Send me this table before running download/analyze.")

def fetch(url, dest):
    if dest.exists() and dest.stat().st_size > 0: print(f"  have {dest.name}"); return
    print(f"  downloading {url}"); tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp); tmp.rename(dest)

def download():
    DATA.mkdir(exist_ok=True)
    fetch(URLS["genome"], DATA / "dm6.fa.gz"); fetch(URLS["phylop"], DATA / "dm6.phyloP27way.wigFix.gz"); fetch(URLS["jaspar"], DATA / "jaspar.meme")
    t = DATA / "encode_experiments.tsv"
    if not t.exists(): print("Run resolve first."); return
    df = pd.read_csv(t, sep="\t").fillna("")
    names = {name.lower() for _, name, _ in read_meme(DATA / "jaspar.meme")}
    sel = df[(df.peak_file != "") & (df.href != "") & (df.target.str.lower().isin(names))]
    print(f"{len(df)} experiments listed; {len(sel)} have a TF with a JASPAR insect motif of the same name; downloading only those")
    sel[["experiment", "target", "peak_file", "output_type"]].to_csv(DATA / "selected_for_download.tsv", sep="\t", index=False)
    for r in sel.itertuples(): fetch(ENCODE + r.href, DATA / f"{r.peak_file}.bed.gz")

def select_experiments(df, motifs):
    """One experiment per TF: the one with most peaks (plan amendment 1). Requires a JASPAR name match."""
    by_name = {}
    for mid, name, pr in motifs: by_name.setdefault(name.lower(), (mid, pr))
    keep = []
    for tf, g in df[(df.peak_file != "") & (df.target != "")].groupby(df.target.str.lower()):
        if tf not in by_name: continue
        best, bestn = None, -1
        for r in g.itertuples():
            f = DATA / f"{r.peak_file}.bed.gz"
            if f.exists():
                n = sum(1 for _ in gzip.open(f, "rt"))
                if n > bestn: best, bestn = r, n
        if best is not None: keep.append((best.target, best.experiment, DATA / f"{best.peak_file}.bed.gz", by_name[tf]))
    return keep

def analyze_sets(sets, genome, phylop, bg, rng, label="real"):
    """sets: list of (tf, experiment, peak_path_or_df, (motif_id, probs)). Returns summary DataFrame and per bin table."""
    summ, bins_out = [], []
    for tf, exp, peaks, (mid, probs) in sets:
        pk = read_narrowpeak(peaks) if not isinstance(peaks, pd.DataFrame) else peaks
        rep, cons = is_simple_repeat(probs)
        for kind in ("motif", "shuffled"):
            pr = probs if kind == "motif" else shuffled(probs, np.random.default_rng(SEED))
            lo = log_odds(pr, bg); thr = score_threshold(lo, bg)
            tab = per_match_table(pk, genome, phylop, lo, thr)
            if tab.empty: summ.append(dict(tf=tf, experiment=exp, motif=mid, kind=kind, simple_repeat=rep, consensus=cons, n_matches=0)); continue
            p, keep, obs = bootstrap_test(tab, rng)
            tab["bin"] = tab.n.map(bin_of)
            for b, g in tab.groupby("bin"): bins_out.append(dict(tf=tf, kind=kind, bin=b, n_matches=len(g), mean_excess=g.excess.mean()))
            top = max((b for b in keep if b != "1"), key=lambda b: obs[b], default=None)
            summ.append(dict(tf=tf, experiment=exp, motif=mid, kind=kind, simple_repeat=rep, consensus=cons, peaks=len(pk),
                             n_matches=len(tab), bins_kept=",".join(keep), p_interior_gt_n1=p,
                             supports_coop=(p is not None and p >= SUPPORT), best_bin=max(keep, key=lambda b: obs[b]) if keep else None,
                             excess_n1=obs.get("1"), excess_best_n2plus=obs.get(top) if top else None))
            if kind == "motif":
                # secondary: score tertiles; sensitivity windows; GC tertiles (descriptive)
                q = tab.score.quantile([1 / 3, 2 / 3]).values
                for lab, sub in (("weak", tab[tab.score <= q[0]]), ("strong", tab[tab.score > q[1]])):
                    m = sub.groupby("bin").excess.agg(["mean", "size"]); m = m[m["size"] >= MIN_PER_BIN]
                    summ[-1][f"best_bin_{lab}"] = m["mean"].idxmax() if len(m) else None
                for hw in SENS_HALF_WINS:
                    t2 = per_match_table(pk, genome, phylop, lo, thr, half_win=hw); p2, _, _ = bootstrap_test(t2, rng) if not t2.empty else (None, None, None)
                    summ[-1][f"p_halfwin_{hw}"] = p2
                gq = tab.gc.quantile([1 / 3, 2 / 3]).values
                for lab, sub in (("lowGC", tab[tab.gc <= gq[0]]), ("highGC", tab[tab.gc > gq[1]])):
                    p3, _, _ = bootstrap_test(sub, rng) if len(sub) else (None, None, None); summ[-1][f"p_{lab}"] = p3
    return pd.DataFrame(summ), pd.DataFrame(bins_out)

def binom_sf(k, n, p):
    from math import comb
    return sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))

def write_report(summ, bins, path, title):
    lines = [f"# {title}", "", "Generated by 26_constraint_test.py. Fixed rules from ANALYSIS_PLAN_constraint_test.md.", ""]
    for kind in ("motif", "shuffled"):
        d = summ[(summ.kind == kind) & (~summ.simple_repeat) & summ.p_interior_gt_n1.notna()]
        k, n = int(d.supports_coop.sum()), len(d)
        lines += [f"## Primary ({kind}, simple repeat motifs excluded)", "", f"- TFs tested: {n}; supporting H_coop (P >= {SUPPORT}): {k}",
                  f"- Binomial test against 0.05: p = {binom_sf(k, n, 0.05):.3g}" if n else "- no TFs testable", ""]
    rep = summ[(summ.kind == "motif") & summ.simple_repeat]
    if len(rep): lines += ["## Simple repeat motifs (reported separately, not in the primary test)", "", rep.to_string(index=False), ""]
    d = summ[(summ.kind == "motif") & (~summ.simple_repeat)]
    if "best_bin_weak" in d:
        order = {b: i for i, b in enumerate(BIN_LABELS)}
        pairs = d.dropna(subset=["best_bin_weak", "best_bin_strong"])
        up = sum(order[a] > order[b] for a, b in zip(pairs.best_bin_weak, pairs.best_bin_strong)); dn = sum(order[a] < order[b] for a, b in zip(pairs.best_bin_weak, pairs.best_bin_strong))
        lines += ["## Secondary (exploratory): most conserved bin, weak vs strong tertile", "", f"- weak at larger n: {up}; weak at smaller n: {dn}; sign test p = {binom_sf(up, up + dn, 0.5):.3g}" if up + dn else "- not testable", ""]
    lines += ["## Per TF summary", "", summ.to_string(index=False), "", "## Mean excess conservation by bin", "", bins.to_string(index=False)]
    Path(path).write_text("\n".join(lines)); print("\n".join(lines[:20]))

def report():
    """Rebuild the report from the saved CSV files (no reanalysis)."""
    summ = pd.read_csv(RES / "constraint_test_summary.csv"); bins = pd.read_csv(RES / "constraint_test_bins.csv")
    for c in ("simple_repeat", "supports_coop"):
        if c in summ: summ[c] = summ[c].astype(str).str.strip().eq("True")
    write_report(summ, bins, RES / "constraint_test_report.md", "Per site conservation versus cluster size (real data)")

def analyze():
    RES.mkdir(exist_ok=True); rng = np.random.default_rng(SEED)
    print("reading genome..."); genome = read_fasta_gz(DATA / "dm6.fa.gz")
    allseq = "".join(genome[c] for c in genome if "_" not in c).upper()
    cnt = np.array([allseq.count(b) for b in "ACGT"], float); bg = cnt / cnt.sum(); print("background ACGT:", np.round(bg, 4)); del allseq
    motifs = read_meme(DATA / "jaspar.meme")
    df = pd.read_csv(DATA / "encode_experiments.tsv", sep="\t").fillna("")
    sets = select_experiments(df, motifs); print(f"{len(sets)} TFs selected")
    chroms = {pk.chrom for _, _, p, _ in sets for pk in read_narrowpeak(p).itertuples()}
    print("reading phyloP (several minutes)..."); phylop = read_wigfix_gz(DATA / "dm6.phyloP27way.wigFix.gz", {c: len(s) for c, s in genome.items()}, needed=chroms)
    S, B = [], []
    for i, one in enumerate(sets, 1):                      # one TF at a time: progress shown, partial results saved
        t0 = time.time()
        try:
            pk = read_narrowpeak(one[2]); on = pk.chrom.isin(genome.keys()).mean()
            if on < 0.9: print(f"  WARNING {one[0]}: only {on:.0%} of peak chromosomes are in the genome file")
            s1, b1 = analyze_sets([one], genome, phylop, bg, rng); S.append(s1); B.append(b1)
            m = s1[s1.kind == "motif"].iloc[0]
            print(f"[{i}/{len(sets)}] {one[0]}: peaks {len(pk)}, matches {m.get('n_matches')}, P(D>0) {m.get('p_interior_gt_n1')}  ({time.time() - t0:.0f} s)", flush=True)
        except Exception as e:
            print(f"[{i}/{len(sets)}] {one[0]}: ERROR {e!r} (skipped)", flush=True)
        if S: pd.concat(S).to_csv(RES / "constraint_test_summary.csv", index=False)
        if B: pd.concat(B).to_csv(RES / "constraint_test_bins.csv", index=False)
    summ, bins = pd.concat(S, ignore_index=True), pd.concat(B, ignore_index=True)
    write_report(summ, bins, RES / "constraint_test_report.md", "Per site conservation versus cluster size (real data)")

# ---------------------------------------------------------------- self test on synthetic data written in the real file formats
def selftest():
    rng = np.random.default_rng(1); tmp = HERE / "selftest_tmp"; tmp.mkdir(exist_ok=True)
    L = 3_000_000; bg = np.array([.29, .21, .21, .29])
    seq = "".join(rng.choice(list("ACGT"), L, p=bg))
    probs = np.full((10, 4), 0.02); cons_str = "TGACCTGAAG"
    for j, ch in enumerate(cons_str): probs[j, "ACGT".index(ch)] = 0.94
    probs /= probs.sum(1, keepdims=True)
    assert not is_simple_repeat(probs)[0] and is_simple_repeat(np.eye(4)[[2, 0] * 4] * 0.9 + 0.025)[0], "repeat check failed"
    lo = log_odds(probs, bg); thr = score_threshold(lo, bg)
    # empirical false positive rate of the threshold on random sequence
    codes = LUT[np.frombuffer(seq[:400000].encode(), dtype=np.uint8)]
    w = 10; win = np.lib.stride_tricks.sliding_window_view(codes, w); cols = np.arange(w)[None, :]
    fpr = float((lo[cols, win].sum(1) >= thr).mean())
    print(f"threshold {thr:.2f}; empirical one strand false positive rate {fpr:.2e} (target <= {P_THRESH:.0e})")
    seql = list(seq)
    def plant(n_sites, summit):
        starts = summit - HALF_WIN + 5 + np.arange(n_sites) * 14
        for s in starts: seql[s:s + 10] = list(cons_str)
        return starts
    results = {}
    for profile in ("cooperative", "independent", "null"):
        sl = list(seq); seql[:] = sl; peaks, sites = [], []
        summits = np.arange(5000, L - 5000, 2500)[:1000]
        for i, sm in enumerate(summits):
            n = 1 + i % 8; st = plant(n, sm); peaks.append((sm, n)); sites += [(s, n) for s in st]
        g = "".join(seql)
        cons = rng.normal(0, 1, L).astype(np.float32)
        n50 = 4
        for s, n in sites:
            if profile == "cooperative": eff = 2.5 * np.exp(-0.5 * ((n - n50) / 1.2) ** 2)
            elif profile == "independent": eff = 2.5 * 0.6 ** (n - 1)
            else: eff = 0.0
            cons[s:s + 10] += eff
        # write real formats
        with gzip.open(tmp / "g.fa.gz", "wt") as f: f.write(">chrS\n" + "\n".join(g[i:i + 80] for i in range(0, L, 80)) + "\n")
        with gzip.open(tmp / "p.wigFix.gz", "wt") as f:
            f.write("fixedStep chrom=chrS start=1 step=1\n"); f.write("\n".join(f"{v:.3f}" for v in cons[:L // 2]) + "\n")
            f.write(f"fixedStep chrom=chrS start={L // 2 + 1} step=1\n"); f.write("\n".join(f"{v:.3f}" for v in cons[L // 2:]) + "\n")
        with gzip.open(tmp / "pk.bed.gz", "wt") as f:
            for sm, n in peaks: f.write(f"chrS\t{sm - 200}\t{sm + 200}\tp\t0\t.\t10\t-1\t-1\t200\n")
        with open(tmp / "m.meme", "w") as f:
            f.write("MEME version 4\n\nALPHABET= ACGT\n\nMOTIF MA9999.1 Synth\nletter-probability matrix: alength= 4 w= 10 nsites= 20 E= 0\n")
            for r in probs: f.write(" ".join(f"{x:.6f}" for x in r) + "\n")
        genome = read_fasta_gz(tmp / "g.fa.gz"); ph = read_wigfix_gz(tmp / "p.wigFix.gz", {"chrS": L})
        assert np.allclose(ph["chrS"][:1000].astype(np.float32), cons[:1000], atol=2e-2), "wigFix reader mismatch"
        mot = read_meme(tmp / "m.meme"); assert np.allclose(mot[0][2], probs, atol=1e-5), "MEME reader mismatch"
        summ, bins = analyze_sets([("Synth", "SYN", tmp / "pk.bed.gz", (mot[0][0], mot[0][2]))], genome, ph, bg, np.random.default_rng(SEED))
        r = summ[summ.kind == "motif"].iloc[0]; rs = summ[summ.kind == "shuffled"].iloc[0]
        results[profile] = (r.p_interior_gt_n1, r.best_bin, rs.get("n_matches"))
        print(f"{profile:<12} P(D > 0) = {r.p_interior_gt_n1}  best bin = {r.best_bin}  matches = {r.n_matches}  | shuffled matches = {rs.n_matches}")
    ok = results["cooperative"][0] >= SUPPORT and results["independent"][0] < SUPPORT and results["null"][0] < SUPPORT
    # calibration: false positive rate of the decision rule on 40 null data sets (excess drawn from one distribution)
    fp = 0
    for k in range(40):
        r2 = np.random.default_rng(100 + k); npk = 600; n = 1 + np.arange(npk) % 8
        t = pd.DataFrame([dict(peak=i, n=int(n[i]), excess=float(e), score=0.0, gc=0.4) for i in range(npk) for e in r2.normal(0, 1, n[i])])
        p, _, _ = bootstrap_test(t, np.random.default_rng(SEED + k)); fp += int(p is not None and p >= SUPPORT)
    print(f"calibration: {fp}/40 null data sets pass the rule (expected about 2)")
    ok = ok and fp <= 6
    print("SELFTEST", "PASSED" if ok else "FAILED")

if __name__ == "__main__":
    {"selftest": selftest, "resolve": resolve, "download": download, "analyze": analyze, "report": report}[sys.argv[1]]()
