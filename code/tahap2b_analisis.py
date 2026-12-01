#!/usr/bin/env python
"""
=====================================================================
TAHAP 2b — ANALISIS HASIL EKSPERIMEN (dijalankan Claude setelah
folder hasil_tahap2 diunggah). Tidak butuh internet.

    python tahap2b_analisis.py <folder_hasil_tahap2> <data_final.csv> <folder_output> [labels.json]

Output:
  tabel/*.csv           -> bahan tabel naskah
  gambar/*.png          -> gambar 300 dpi, teks >= 8 pt, aman cetak hitam-putih
  HASIL_ANALISIS.md     -> ringkasan semua angka + aturan lifecycle

Komentar reviewer yang dijawab:
  Major 1 (mean±SD, Wilcoxon, NPMI/Perplexity/Silhouette, sebelum/sesudah koreksi)
  Major 3 (slope OLS + Mann-Kendall + Sen, sliding window, aturan lifecycle eksplisit)
  Major 6 (min_cluster_size), Major 7 (runtime), Minor 5 (raw data per tahun,
  ablation), Minor 11 (kurva K = 2..15)
=====================================================================
"""
import json
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES, DATA, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
LABELS = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else {}
TAB, FIG = os.path.join(OUT, "tabel"), os.path.join(OUT, "gambar")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# ── parameter analisis temporal & lifecycle (dilaporkan di naskah) ─────
FULL = (2010, 2025)          # tahun penuh
PARTIAL = 2026               # tahun parsial, dilaporkan terpisah
WINDOW = 5                   # jendela "recent" = 5 tahun penuh terakhir (2021–2025)
EARLY = (2010, 2015)         # periode awal untuk pangsa awal
THR = 0.0020                 # ambang slope proporsi (prop/thn) aturan utama (adopsi Daffa, D15)
THR_TIGHT = 0.0035           # ambang ketat (sensitivitas)
EMERG_EARLY = 0.01           # pangsa awal < 1% → kandidat Emerging
EMERG_RECENT = 0.03          # pangsa 2021–2025 >= 3% untuk Emerging
EMERG_FIRST = 2018           # tahun aktif pertama >= 2018 → kandidat Emerging
MIN_DOCS = 15                # minimum dokumen 2010–2025 agar topik diklasifikasi
# aturan lama (perubahan relatif dalam jendela) dipertahankan sebagai varian sensitivitas
TAU = 0.20
SENS_TAU = [0.10, 0.20, 0.30]
SENS_WIN = [4, 5, 6]
ALPHA = 0.05

# ── gaya gambar: naskah IJISA (cetak hitam-putih) ─────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "axes.edgecolor": "#666666", "axes.linewidth": 0.8,
    "lines.linewidth": 1.6, "savefig.dpi": 300, "savefig.bbox": "tight",
})
COL = {"LDA": "#257de0", "BERTopic": "#f47230"}            # validated (dataviz)
MRK = {"LDA": "o", "BERTopic": "s"}
LS = {"LDA": "-", "BERTopic": "--"}
PHASE_STYLE = {"Emerging": ("#00b894", "^"), "Growth": ("#008a17", "P"),
               "Maturity": ("#257de0", "o"), "Declining": ("#ec4647", "v"),
               "Insufficient data": ("#9c9c9c", "x")}
W_FULL = 6.5                                                # inci (lebar teks)


def load(name):
    p = os.path.join(RES, f"{name}.jsonl")
    if not os.path.exists(p):
        return pd.DataFrame()
    rows = []
    for l in open(p, encoding="utf-8"):
        if l.strip():
            try:
                rows.append(json.loads(l))
            except json.JSONDecodeError:      # baris terpotong saat run dihentikan
                pass
    return pd.DataFrame(rows)


def msd(s, d=4):
    s = pd.to_numeric(pd.Series(s), errors="coerce").dropna()
    if len(s) == 0:
        return "—"
    return f"{s.mean():.{d}f} ± {s.std(ddof=1):.{d}f}" if len(s) > 1 else f"{s.mean():.{d}f}"


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


REPORT = []


def section(title, body):
    REPORT.append(f"\n## {title}\n\n{body}\n")


def savefig(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


cfg = json.load(open(os.path.join(RES, "config_used.json")))
env = json.load(open(os.path.join(RES, "env.json"))) if os.path.exists(os.path.join(RES, "env.json")) else {}
ksel = json.load(open(os.path.join(RES, "k_selected.json")))
K_STAR = ksel["K_star"]
DRY = cfg.get("dry_run", False)
REPORT.append("# Hasil Analisis Tahap 2" + ("  —  ⚠️ DRY-RUN, ANGKA TIDAK SAH" if DRY else ""))
REPORT.append(f"\nSeeds: {cfg['seeds']} | K* LDA = {K_STAR} | top-N = {cfg['top_n_words']} | "
              f"min_cluster_size = {cfg['bertopic']['hdbscan'].get('min_cluster_size_value')}")

# ════════════════════════════════════════════════════════════════════
# A. LINGKUNGAN & HYPERPARAMETER (Major 2, Minor 5)
# ════════════════════════════════════════════════════════════════════
if env:
    hw = (f"- CPU: {env.get('cpu_model', env.get('processor', '?'))} ({env.get('cpu_count')} cores), "
          f"RAM {env.get('ram_gb', '?')} GB, GPU: {env.get('gpu', 'none')}\n"
          f"- Python {env.get('python', '').split()[0]} | " +
          ", ".join(f"{k} {v}" for k, v in env.get("libraries", {}).items()))
    section("A. Hardware & software", hw)
section("A2. Konfigurasi (untuk tabel hyperparameter)", "```json\n" + json.dumps(
    {k: cfg[k] for k in ["lda", "bertopic", "evaluation", "data"] if k in cfg}, indent=2) + "\n```")
rep = os.path.join(RES, "repro_check.json")
if os.path.exists(rep):
    section("A3. Cek reproduksi preprocessing", "```json\n" + open(rep).read() + "\n```")

# ════════════════════════════════════════════════════════════════════
# B. K-SEARCH (Minor 11)
# ════════════════════════════════════════════════════════════════════
KS = load("ksearch")
if len(KS):
    g = KS.groupby("K").agg(
        cv_mean=("cv_V6_final", "mean"), cv_sd=("cv_V6_final", "std"),
        cvnat_mean=("cv_native", "mean"), cvnat_sd=("cv_native", "std"),
        npmi_mean=("npmi_final", "mean"), td_mean=("td_final", "mean"),
        perp_mean=("perplexity_in", "mean"), perp_sd=("perplexity_in", "std"),
        n=("seed", "count")).reset_index()
    g.round(4).to_csv(os.path.join(TAB, "ksearch.csv"), index=False)
    t = pd.DataFrame({"K": g.K,
                      "Cv (shared ref.)": [f"{m:.4f} ± {s:.4f}" for m, s in zip(g.cv_mean, g.cv_sd)],
                      "Cv (native)": [f"{m:.4f} ± {s:.4f}" for m, s in zip(g.cvnat_mean, g.cvnat_sd)],
                      "NPMI": g.npmi_mean.round(4), "TD": g.td_mean.round(3),
                      "Perplexity": [f"{m:.1f} ± {s:.1f}" for m, s in zip(g.perp_mean, g.perp_sd)]})
    pk = []
    base = KS[KS.K == ksel.get("auto_argmax_K", K_STAR)].set_index("seed")["cv_V6_final"]
    for k in g.K:
        o = KS[KS.K == k].set_index("seed")["cv_V6_final"].loc[base.index]
        pk.append(1.0 if k == ksel.get("auto_argmax_K", K_STAR) else float(stats.wilcoxon(base, o).pvalue))
    t["p vs best-mean K (Wilcoxon)"] = [f"{x:.4f}" for x in pk]
    fr = stats.friedmanchisquare(*[KS[KS.K == k].sort_values("seed")["cv_V6_final"].values for k in g.K]).pvalue
    t.to_csv(os.path.join(TAB, "ksearch_table.csv"), index=False)
    section("B. LDA: pencarian K (mean ± SD antar seed)", md_table(t) + f"\n\nFriedman test (Cv antar K): p = {fr:.4f}."
            f"\n\nK dengan rata-rata Cv tertinggi = {ksel.get('auto_argmax_K')}; K* terpilih = **{K_STAR}**. Alasan: {ksel['rule']}")

    fig, ax = plt.subplots(1, 2, figsize=(W_FULL, 2.6))
    a = ax[0]
    a.fill_between(g.K, g.cv_mean - g.cv_sd, g.cv_mean + g.cv_sd, color=COL["LDA"], alpha=0.15, lw=0)
    a.plot(g.K, g.cv_mean, marker="o", ms=4, color=COL["LDA"], label="Cv, shared reference")
    a.plot(g.K, g.cvnat_mean, marker="^", ms=4, color="#555555", ls="--", label="Cv, native corpus")
    a.axvline(K_STAR, color="#999999", lw=0.8, ls=":")
    K_AUTO = ksel.get("auto_argmax_K")
    if K_AUTO and K_AUTO != K_STAR:
        a.axvline(K_AUTO, color="#cccccc", lw=0.8, ls=":")
        a.text(K_AUTO, 0.02, f" max mean\n K = {K_AUTO}", transform=a.get_xaxis_transform(),
               fontsize=8, color="#666666", ha="left", va="bottom")
    a.text(K_STAR, 0.02, f" K* = {K_STAR}", transform=a.get_xaxis_transform(),
           fontsize=8, color="#444444", ha="left", va="bottom")
    a.set_xlabel("Number of topics (K)")
    a.set_ylabel("Topic coherence (Cv)")
    a.set_xticks(g.K)
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    a.set_title("(a) Coherence, mean ± SD over seeds", loc="left")
    b = ax[1]
    b.fill_between(g.K, g.perp_mean - g.perp_sd, g.perp_mean + g.perp_sd, color=COL["LDA"], alpha=0.15, lw=0)
    b.plot(g.K, g.perp_mean, marker="o", ms=4, color=COL["LDA"])
    b.set_xlabel("Number of topics (K)")
    b.set_ylabel("Perplexity (in-sample)")
    b.set_xticks(g.K)
    b.set_title("(b) Perplexity, mean ± SD over seeds", loc="left")
    fig.tight_layout()
    savefig(fig, "fig_ksearch.png")

# ════════════════════════════════════════════════════════════════════
# C. PERBANDINGAN UTAMA + UJI STATISTIK (Major 1 a,b,c)
# ════════════════════════════════════════════════════════════════════
M = load("main")


def rank_biserial(d):
    d = np.asarray(d, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, idx in enumerate(o):
        run = max(run, (len(p) - i) * p[idx])
        adj[idx] = min(1.0, run)
    return adj


if len(M):
    L, B = M[M.model == "LDA"].set_index("seed"), M[M.model == "BERTopic"].set_index("seed")
    rows = [("Number of topics", "n_topics", 2), ("Topic coherence Cv", "cv_V6_final", 4),
            ("NPMI", "npmi_final", 4), ("Topic diversity (10 unigrams)", "td_final", 4),
            ("Topic diversity (raw terms)", "td_raw", 4),
            ("Silhouette, SBERT space (cosine)", "sil_sbert", 4),
            ("Silhouette, UMAP space", "sil_umap", 4),
            ("Perplexity, in-sample", "perplexity_in", 1), ("Perplexity, held-out 20%", "perplexity_heldout", 1),
            ("Outliers before reduction (%)", "outliers_before_pct", 2),
            ("Unassigned documents", "n_unassigned", 1),
            ("Fit time (s)", "fit_s", 2), ("Embedding time (s)", "encode_s", 2)]
    ALT = {}
    for k_alt in (4, 2):
        d_alt = load(f"main_lda_K{k_alt}")
        if len(d_alt) and k_alt != K_STAR:
            ALT[k_alt] = d_alt.set_index("seed")
    t = pd.DataFrame([{"Metric": n, f"LDA (K={K_STAR}, main)": msd(L[c], d) if c in L else "—",
                       **{f"LDA (K={k}, alternative)": (msd(X[c], d) if c in X else "—") for k, X in ALT.items()},
                       "BERTopic": msd(B[c], d) if c in B else "—"}
                      for n, c, d in rows])
    t.to_csv(os.path.join(TAB, "main_comparison.csv"), index=False)

    def cliffs_delta(b, a):
        b, a = np.asarray(b, float), np.asarray(a, float)
        return float(np.mean(np.sign(b[:, None] - a[None, :])))

    def mag(dl):
        x = abs(dl)
        return "negligible" if x < 0.147 else "small" if x < 0.33 else "medium" if x < 0.474 else "large"

    tests = []
    for kname, LL in [(K_STAR, L)] + list(ALT.items()):
        for name, col in [("Cv", "cv_V6_final"), ("NPMI", "npmi_final"), ("Topic diversity", "td_final")]:
            j = LL.index.intersection(B.index)
            a, b = LL.loc[j, col].astype(float), B.loc[j, col].astype(float)
            d = (b - a).values
            try:
                w = stats.wilcoxon(b, a, zero_method="wilcox", alternative="two-sided")
                p, W = float(w.pvalue), float(w.statistic)
            except ValueError:
                p, W = 1.0, float("nan")
            u = stats.mannwhitneyu(b, a, alternative="two-sided")
            cd = cliffs_delta(b.values, a.values)
            tests.append({"Comparison": f"BERTopic vs LDA K={kname}" + (" (main)" if kname == K_STAR else " (alternative)"),
                          "Metric": name, "n": len(j), "Mean diff (BERTopic−LDA)": round(d.mean(), 4),
                          "Wilcoxon W": W, "p (Wilcoxon)": p, "rank-biserial r": round(rank_biserial(d), 3),
                          "U": float(u.statistic), "p (Mann–Whitney U)": float(u.pvalue),
                          "Cliff's δ": round(cd, 3), "|δ| magnitude": mag(cd),
                          "BERTopic > LDA in": f"{int((d > 0).sum())}/{len(d)} seeds"})
    T = pd.DataFrame(tests)
    for c_raw, c_adj in [("p (Wilcoxon)", "p Holm (Wilcoxon)"), ("p (Mann–Whitney U)", "p Holm (Mann–Whitney U)")]:
        T[c_adj] = np.nan
        for _, idx in T.groupby("Comparison").groups.items():
            T.loc[idx, c_adj] = holm(T.loc[idx, c_raw])
    T.to_csv(os.path.join(TAB, "statistical_tests.csv"), index=False)
    Tf = T.copy()
    for c in ["p (Wilcoxon)", "p (Mann–Whitney U)", "p Holm (Wilcoxon)", "p Holm (Mann–Whitney U)"]:
        Tf[c] = Tf[c].map(lambda x: f"{x:.4g}")
    note = ("\n\nCatatan: dengan n pasangan, p Wilcoxon dua sisi terkecil yang mungkin = "
            f"{2 / 2 ** len(L.index.intersection(B.index)):.4g}. Wilcoxon memasangkan seed bernomor sama (pemasangan ini "
            "arbitrer antar-model), sehingga uji independen Mann–Whitney U + Cliff's δ dilaporkan juga. Holm dikoreksi per "
            "perbandingan (3 metrik). Ambang |δ|: <0,147 negligible, <0,33 small, <0,474 medium, selainnya large (Romano dkk., 2006).")
    section("C. Perbandingan utama (mean ± SD)", md_table(t))
    section("C2. Uji statistik (berpasangan per seed + independen; koreksi Holm untuk 3 metrik)", md_table(Tf) + note)

    fig, ax = plt.subplots(1, 3, figsize=(W_FULL, 2.4))
    for a, (lab, col) in zip(ax, [("Topic coherence (Cv)", "cv_V6_final"), ("NPMI", "npmi_final"),
                                  ("Topic diversity", "td_final")]):
        for i, mdl in enumerate(["LDA", "BERTopic"]):
            v = M.loc[M.model == mdl, col].astype(float).values
            x = np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v))
            a.scatter(x, v, s=14, marker=MRK[mdl], color=COL[mdl], alpha=0.75, lw=0)
            a.hlines(v.mean(), i - 0.25, i + 0.25, color="#191919", lw=1.4)
        a.set_xticks([0, 1])
        a.set_xticklabels(["LDA", "BERTopic"])
        a.set_xlim(-0.6, 1.6)
        a.set_ylabel(lab)
        a.grid(axis="x", visible=False)
    fig.tight_layout()
    savefig(fig, "fig_main_comparison.png")

    # ── C3. Sebelum/sesudah koreksi fair coherence (Major 1e) ──────────
    var = [("V0 Native corpus (each model's own tokens)", "cv_V0_native", "cov_V0"),
           ("V1 Shared reference, no correction", "cv_V1_noLemma_noSplit", "cov_V1"),
           ("V2 + lemmatization alignment only", "cv_V2_lemma_only", "cov_V2"),
           ("V3 + phrase splitting only", "cv_V3_split_only", "cov_V3"),
           ("V4 + both corrections (ver3.0 manuscript)", "cv_V4_ver3", "cov_V4"),
           ("V5 + reference tokenization cleaned", "cv_V5_cleanRef", "cov_V5"),
           ("V6 + equal N = 10 unigrams (final)", "cv_V6_final", "cov_V6")]
    vt = pd.DataFrame([{"Variant": n, "LDA Cv": msd(L[c]) if c in L else "—",
                        "LDA word coverage": msd(L[cv], 3) if cv in L else "—",
                        "BERTopic Cv": msd(B[c]) if c in B else "—",
                        "BERTopic word coverage": msd(B[cv], 3) if cv in B else "—"} for n, c, cv in var])
    vt.to_csv(os.path.join(TAB, "fair_coherence_variants.csv"), index=False)
    section("C3. Cv sebelum/sesudah setiap koreksi (Major 1e)",
            md_table(vt) + "\n\n*word coverage* = proporsi kata topik yang ditemukan di kamus korpus referensi "
            "(kata yang tidak ditemukan terbuang dari perhitungan Cv).")

    # ── C4. Outlier & reduce_outliers (ablation) ──────────────────────
    if "noReduce_cv_V6" in B:
        ot = pd.DataFrame([{"Setting": "Without reduce_outliers", "Cv": msd(B.noReduce_cv_V6),
                            "TD": msd(B.noReduce_td_final), "NPMI": msd(B.noReduce_npmi),
                            "Outliers (%)": msd(B.outliers_before_pct, 2),
                            "Silhouette (UMAP)": msd(B.sil_umap_before_reduction)},
                           {"Setting": "With reduce_outliers (c-TF-IDF)", "Cv": msd(B.cv_V6_final),
                            "TD": msd(B.td_final), "NPMI": msd(B.npmi_final),
                            "Outliers (%)": msd(100 * B.outliers_after / (B.outliers_after * 0 + cfg["data"]["n_docs_bertopic"]), 2),
                            "Silhouette (UMAP)": msd(B.sil_umap)}])
        ot.to_csv(os.path.join(TAB, "outlier_reduction.csv"), index=False)
        section("C4. Efek reduce_outliers (BERTopic)", md_table(ot))

# ════════════════════════════════════════════════════════════════════
# D. K SETARA (asimetri K = 4 vs 10)
# ════════════════════════════════════════════════════════════════════
MT = load("matched")
if len(MT) and len(M):
    rows = [{"Configuration": f"LDA K={K_STAR} (main)", "Topics": msd(L.n_topics, 1), "Cv": msd(L.cv_V6_final),
             "NPMI": msd(L.npmi_final), "TD": msd(L.td_final), "Silhouette SBERT": msd(L.sil_sbert)},
            {"Configuration": "BERTopic (main)", "Topics": msd(B.n_topics, 1), "Cv": msd(B.cv_V6_final),
             "NPMI": msd(B.npmi_final), "TD": msd(B.td_final), "Silhouette SBERT": msd(B.sil_sbert)}]
    for c, g in MT.groupby("config"):
        rows.append({"Configuration": c, "Topics": msd(g.n_topics, 1), "Cv": msd(g.cv_V6_final),
                     "NPMI": msd(g.npmi_final), "TD": msd(g.td_final), "Silhouette SBERT": msd(g.sil_sbert)})
    mt = pd.DataFrame(rows)
    mt.to_csv(os.path.join(TAB, "matched_k.csv"), index=False)
    fb = int(MT.get("min_df_fallback", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())
    section("D. Perbandingan pada jumlah topik setara", md_table(mt) +
            (f"\n\n⚠️ min_df fallback dipakai pada {fb} run." if fb else ""))

# ════════════════════════════════════════════════════════════════════
# E. SENSITIVITAS min_cluster_size (Major 6)
# ════════════════════════════════════════════════════════════════════
MC = load("mcs")
if len(MC):
    g = MC.groupby("min_cluster_size")
    mc = pd.DataFrame({"min_cluster_size": list(g.groups.keys()),
                       "Topics": [msd(x.n_topics, 1) for _, x in g],
                       "Topics (range)": [f"{int(x.n_topics.min())}–{int(x.n_topics.max())}" for _, x in g],
                       "Outliers before reduction (%)": [msd(x.outliers_before_pct, 1) for _, x in g],
                       "Cv": [msd(x.cv_V6_final) for _, x in g], "NPMI": [msd(x.npmi_final) for _, x in g],
                       "TD": [msd(x.td_final) for _, x in g], "Silhouette UMAP": [msd(x.sil_umap) for _, x in g]})
    mc.to_csv(os.path.join(TAB, "mcs_sensitivity.csv"), index=False)
    section("E. Sensitivitas min_cluster_size (HDBSCAN)", md_table(mc))
    s = MC.groupby("min_cluster_size").agg(nt=("n_topics", "mean"), nts=("n_topics", "std"),
                                           cv=("cv_V6_final", "mean"), cvs=("cv_V6_final", "std")).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(W_FULL, 2.4))
    ax[0].errorbar(s.min_cluster_size, s.nt, yerr=s.nts, marker="s", ms=4, color=COL["BERTopic"], capsize=3)
    ax[0].set_xlabel("HDBSCAN min_cluster_size")
    ax[0].set_ylabel("Number of topics")
    ax[0].set_title("(a) Topics found", loc="left")
    ax[1].errorbar(s.min_cluster_size, s.cv, yerr=s.cvs, marker="s", ms=4, color=COL["BERTopic"], capsize=3)
    ax[1].set_xlabel("HDBSCAN min_cluster_size")
    ax[1].set_ylabel("Topic coherence (Cv)")
    ax[1].set_title("(b) Coherence", loc="left")
    for a in ax:
        a.set_xticks(s.min_cluster_size)
    fig.tight_layout()
    savefig(fig, "fig_mcs_sensitivity.png")

# ════════════════════════════════════════════════════════════════════
# F. ABLATION (Minor 5, Major 4)
# ════════════════════════════════════════════════════════════════════
AB = load("ablation")
if len(AB) and len(M):
    names = {"emb:sentence-transformers/all-MiniLM-L12-v2": "Embedding: all-MiniLM-L12-v2 (English, 12 layers)",
             "emb:sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": "Embedding: paraphrase-multilingual-MiniLM-L12-v2 (50+ languages)",
             "dimred:pca": "Dimensionality reduction: PCA instead of UMAP",
             "cluster:kmeans": "Clustering: k-means instead of HDBSCAN",
             "input:title_only": "Input: title only (no abstracts)",
             "ctfidf:bm25_off": "c-TF-IDF: BM25 weighting off",
             "vectorizer:unigram": "Vectorizer: unigrams only (no bigrams)"}
    rows = [{"Model": "BERTopic", "Variant": "Main (all-MiniLM-L6-v2, UMAP, HDBSCAN, title+abstract)",
             "Topics": msd(B.n_topics, 1), "Cv": msd(B.cv_V6_final), "NPMI": msd(B.npmi_final),
             "TD": msd(B.td_final), "Silhouette UMAP": msd(B.sil_umap), "ΔCv vs main": "—", "p (Wilcoxon, Cv)": "—"}]

    def _paired(g, ref):
        x = g.set_index("seed").cv_V6_final.astype(float)
        j = x.index.intersection(ref.index)
        if len(j) < 2:
            return "—", "—"
        dd = x.loc[j] - ref.loc[j, "cv_V6_final"].astype(float)
        try:
            pv = stats.wilcoxon(dd).pvalue
        except ValueError:
            pv = 1.0
        return f"{dd.mean():+.4f}", f"{pv:.4g}"
    for (mdl, v), g in AB.groupby(["model", "variant"], sort=False):
        rows.append({"Model": mdl, "Variant": names.get(v, v) + (f" [≥1 topic in {int((g.n_topics > 0).sum())}/{len(g)} seeds]" if (g.n_topics == 0).any() else ""),
                     "Topics": msd(g.n_topics, 1),
                     "Cv": msd(g.cv_V6_final), "NPMI": msd(g.npmi_final), "TD": msd(g.td_final),
                     "Silhouette UMAP": msd(g.sil_umap) if "sil_umap" in g and g.sil_umap.notna().any() else "—",
                     **dict(zip(["ΔCv vs main", "p (Wilcoxon, Cv)"], _paired(g, B if mdl == "BERTopic" else L)))})
    rows.append({"Model": "LDA", "Variant": f"Main (K={K_STAR}, title+abstract)", "Topics": msd(L.n_topics, 1),
                 "Cv": msd(L.cv_V6_final), "NPMI": msd(L.npmi_final), "TD": msd(L.td_final), "Silhouette UMAP": "—",
                 "ΔCv vs main": "—", "p (Wilcoxon, Cv)": "—"})
    ab = pd.DataFrame(rows)
    ab.to_csv(os.path.join(TAB, "ablation.csv"), index=False)
    section("F. Ablation", md_table(ab) + "\n\nΔCv dan p: dibandingkan berpasangan per seed dengan konfigurasi utama model yang sama "
            "(BERTopic utama atau LDA utama).")

# ════════════════════════════════════════════════════════════════════
# G. SKALABILITAS (Major 7)
# ════════════════════════════════════════════════════════════════════
SC = load("scal")
if len(SC):
    g = SC.groupby("n_docs").mean(numeric_only=True).reset_index()
    sc = g[["n_docs", "lda_fit_s", "bert_encode_s", "bert_umap_s", "bert_hdbscan_s", "bert_pipeline_fit_s"]].round(2)
    sc.to_csv(os.path.join(TAB, "scalability.csv"), index=False)
    section("G. Runtime vs ukuran korpus (rata-rata 3 seed, detik)", md_table(sc))
    fig, ax = plt.subplots(figsize=(W_FULL * 0.55, 2.4))
    ax.plot(g.n_docs, g.lda_fit_s, marker="o", ms=4, color=COL["LDA"], ls=LS["LDA"], label="LDA (fit)")
    tot = g.bert_pipeline_fit_s + g.bert_encode_s.fillna(0)
    ax.plot(g.n_docs, tot, marker="s", ms=4, color=COL["BERTopic"], ls=LS["BERTopic"],
            label="BERTopic (embedding + fit)")
    ax.set_xlabel("Number of documents")
    ax.set_ylabel("Runtime (s)")
    ax.legend(frameon=False)
    fig.tight_layout()
    savefig(fig, "fig_scalability.png")

# ════════════════════════════════════════════════════════════════════
# H. TEMPORAL & LIFECYCLE (Major 3, Minor 5)
# ════════════════════════════════════════════════════════════════════
def mann_kendall(x):
    x = np.asarray(x, float)
    n = len(x)
    s = sum(np.sign(x[j] - x[i]) for i, j in combinations(range(n), 2))
    _, counts = np.unique(x, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - sum(c * (c - 1) * (2 * c + 5) for c in counts)) / 18
    z = 0.0 if s == 0 or var == 0 else (s - np.sign(s)) / np.sqrt(var)
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    tau = s / (n * (n - 1) / 2)
    slopes = [(x[j] - x[i]) / (j - i) for i, j in combinations(range(n), 2)]
    return float(tau), float(p), float(np.median(slopes))


def classify_rc(share, years, counts, tau=TAU, win=WINDOW):
    """Aturan lama (v1): perubahan relatif RC = slope·(W−1)/mean di jendela W tahun terakhir."""
    yrs = np.asarray(years)
    first = yrs[np.argmax(counts >= 2)] if (counts >= 2).any() else None
    w = yrs >= FULL[1] - win + 1
    sl = stats.linregress(yrs[w], share[w])
    m = share[w].mean()
    rc = sl.slope * (win - 1) / m if m > 0 else 0.0
    if counts.sum() < MIN_DOCS:
        return "Insufficient data", rc
    if first is not None and first >= FULL[1] - win + 1 and sl.slope > 0:
        return "Emerging", rc
    if rc >= tau:
        return "Growth", rc
    if rc <= -tau:
        return "Declining", rc
    return "Maturity", rc


def trend_stats(share, years, counts):
    yrs = np.asarray(years)
    tau_mk, p_mk, sen = mann_kendall(share)
    ols = stats.linregress(yrs, share)
    w = yrs >= FULL[1] - WINDOW + 1
    olsr = stats.linregress(yrs[w], share[w])
    act = yrs[counts > 0]
    return dict(tau_mk=tau_mk, p_mk=p_mk, sen=sen, ols=ols.slope, ols_p=ols.pvalue,
                ols_rec=olsr.slope, ols_rec_p=olsr.pvalue,
                first=int(act.min()) if len(act) else None,
                early=float(share[(yrs >= EARLY[0]) & (yrs <= EARLY[1])].mean()),
                recent=float(share[w].mean()), total=int(counts.sum()))


def classify(st, thr=THR, strict=False):
    """Aturan utama (adopsi paket Daffa, keputusan D15), dievaluasi berurutan."""
    if st["total"] < MIN_DOCS:
        return "Insufficient data"
    if ((st["first"] is not None and st["first"] >= EMERG_FIRST) or st["early"] < EMERG_EARLY) \
            and st["ols_rec"] > 0 and st["recent"] >= EMERG_RECENT:
        return "Emerging"
    sig = st["p_mk"] < ALPHA
    if strict:
        return "Growth" if sig and st["sen"] > 0 else "Declining" if sig and st["sen"] < 0 else "Maturity"
    if (sig and st["sen"] > 0) or (st["ols"] >= thr and st["ols_rec"] >= thr):
        return "Growth"
    if (sig and st["sen"] < 0) or (st["ols"] <= -thr and st["ols_rec"] <= -thr) \
            or (st["early"] > 0 and st["recent"] < 0.5 * st["early"] and st["ols_rec"] < 0):
        return "Declining"
    return "Maturity"


def classify_recent_only(st):
    if st["early"] < EMERG_EARLY and st["ols_rec"] > 0:
        return "Emerging"
    return "Growth" if st["ols_rec"] >= THR_TIGHT else "Declining" if st["ols_rec"] <= -THR_TIGHT else "Maturity"


A = pd.read_csv(os.path.join(RES, "assignments_main.csv"))
D = pd.read_csv(DATA)
REF = 42 if f"lda_s42" in A else int([c for c in A if c.startswith("lda_s")][0].split("_s")[1])
TOPW = load("topics")
years_full = list(range(FULL[0], FULL[1] + 1))
life_all, raw_tables = [], {}

_alt_path = os.path.join(RES, "assignments_lda_K4.csv")
LC_SOURCES = [("LDA", A, f"lda_s{REF}", "main", "L", "LDA"), ("BERTopic", A, f"bert_s{REF}", "main", "B", "BERTopic")]
if os.path.exists(_alt_path) and K_STAR != 4:
    LC_SOURCES.append(("LDA K=4 (alternative)", pd.read_csv(_alt_path), f"lda_s{REF}", "main_K4", "A", "LDA"))
for mdl, AA, col, exp_name, pref, base in LC_SOURCES:
    if col not in AA:
        continue
    words = TOPW[(TOPW.exp == exp_name) & (TOPW.run == f"s{REF}") & (TOPW.model == base)]
    words = words.iloc[0]["words"] if len(words) else []
    a = AA[[col, "year"]].rename(columns={col: "topic"})
    a = a[a.topic >= 0]
    a = a[a.year.notna()]
    a["year"] = a.year.astype(int)
    ct = pd.crosstab(a.topic, a.year).reindex(columns=years_full + [PARTIAL], fill_value=0)
    ct.index = [f"{pref}{int(t) + 1}" for t in ct.index]
    tot_year = a[a.year.between(*FULL)].groupby("year").size().reindex(years_full, fill_value=0)
    raw = ct.copy()
    raw.columns = [str(c) + (" (partial)" if c == PARTIAL else "") for c in raw.columns]
    raw["Total 2010–2025"] = ct[years_full].sum(axis=1)
    raw.loc["All documents"] = list(a.groupby("year").size().reindex(years_full + [PARTIAL], fill_value=0)) + [tot_year.sum()]
    fname = mdl.split(" ")[0] + ("_K4alt" if pref == "A" else "")
    raw.to_csv(os.path.join(TAB, f"temporal_raw_counts_{fname}.csv"))
    raw_tables[mdl] = raw
    share = ct[years_full].div(tot_year.replace(0, np.nan), axis=1).fillna(0)
    share.round(4).to_csv(os.path.join(TAB, f"temporal_share_{fname}.csv"))

    for i, t in enumerate(ct.index):
        sh = share.loc[t].values.astype(float)
        cnt = ct.loc[t, years_full].values.astype(int)
        st = trend_stats(sh, years_full, cnt)
        ph = classify(st)
        variants = {"Tight threshold (±0.0035)": classify(st, thr=THR_TIGHT),
                    "Strict (MK p<0.05 only)": classify(st, strict=True),
                    "Recent window only": classify_recent_only(st),
                    f"Relative change (τ={TAU}, W={WINDOW})": classify_rc(sh, years_full, cnt)[0]}
        tid = int(t[1:]) - 1
        lab = LABELS.get(mdl, {}).get(str(tid + 1), "") if pref != "A" else ""
        row = {
            "Model": mdl, "Topic": t, "Label": lab,
            "Top words": ", ".join(words[tid][:6]) if tid < len(words) else "",
            "Docs 2010–2025": st["total"], f"Docs {PARTIAL} (partial)": int(ct.loc[t, PARTIAL]),
            "First active year": st["first"],
            f"Share {EARLY[0]}–{EARLY[1]} (%)": round(100 * st["early"], 2),
            f"Share {FULL[1] - WINDOW + 1}–{FULL[1]} (%)": round(100 * st["recent"], 2),
            "OLS slope 2010–2025 (pp/yr)": round(100 * st["ols"], 3), "OLS p (full)": round(st["ols_p"], 4),
            "MK tau": round(st["tau_mk"], 3), "MK p": round(st["p_mk"], 4), "Sen slope (pp/yr)": round(100 * st["sen"], 3),
            f"OLS slope {FULL[1] - WINDOW + 1}–{FULL[1]} (pp/yr)": round(100 * st["ols_rec"], 3),
            "OLS p (recent)": round(st["ols_rec_p"], 4),
            "Relative change in window": round(classify_rc(sh, years_full, cnt)[1], 3),
            "Phase": ph,
        }
        row.update({f"Alt: {k}": v for k, v in variants.items()})
        row["Agreement with alternatives"] = f"{sum(v == ph for v in variants.values())}/{len(variants)}"
        life_all.append(row)

    # small multiples share per tahun
    nt = len(ct.index)
    ncol = 5 if nt > 4 else nt
    nrow = int(np.ceil(nt / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(W_FULL, 1.45 * nrow + 0.3), sharex=True, sharey=True, squeeze=False)
    tot26 = int((a.year == PARTIAL).sum())
    for k, t in enumerate(ct.index):
        ax = axs[k // ncol][k % ncol]
        sh = 100 * share.loc[t].values
        ax.plot(years_full, sh, color=COL[base], lw=1.2, marker=MRK[base], ms=2.5)
        ma = pd.Series(sh).rolling(3, center=True).mean()
        ax.plot(years_full, ma, color="#191919", lw=0.9, ls=":")
        w = np.array(years_full) >= FULL[1] - WINDOW + 1
        sl = stats.linregress(np.array(years_full)[w], sh[w])
        xx = np.array(years_full)[w]
        ax.plot(xx, sl.intercept + sl.slope * xx, color="#191919", lw=1.4)
        if tot26:
            ax.scatter([PARTIAL], [100 * ct.loc[t, PARTIAL] / tot26], s=10, facecolors="none",
                       edgecolors="#666666", lw=0.8)
        lab = LABELS.get(mdl, {}).get(t[1:], "") if pref != "A" else ""
        ax.set_title(f"{t}", loc="left", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_xticks([2010, 2017, 2024])
    for k in range(nt, nrow * ncol):
        axs[k // ncol][k % ncol].axis("off")
    fig.supxlabel("Year", fontsize=8)
    fig.supylabel("Share of the year's documents (%)", fontsize=8)
    pass
    fig.tight_layout()
    savefig(fig, f"fig_temporal_{fname}.png")

LC = pd.DataFrame(life_all)
if len(LC):
    LC.to_csv(os.path.join(TAB, "lifecycle.csv"), index=False)
    R = f"{FULL[1] - WINDOW + 1}–{FULL[1]}"
    rules = pd.DataFrame([
        {"Order": 0, "Phase": "Insufficient data", "Decision rule": f"documents 2010–2025 < {MIN_DOCS}"},
        {"Order": 1, "Phase": "Emerging", "Decision rule": f"(first active year ≥ {EMERG_FIRST} OR share {EARLY[0]}–{EARLY[1]} < {EMERG_EARLY:.0%}) AND OLS slope {R} > 0 AND share {R} ≥ {EMERG_RECENT:.0%}"},
        {"Order": 2, "Phase": "Growth", "Decision rule": f"(MK p < {ALPHA} AND Sen slope > 0) OR (OLS slope 2010–2025 ≥ +{THR} AND OLS slope {R} ≥ +{THR})"},
        {"Order": 3, "Phase": "Declining", "Decision rule": f"(MK p < {ALPHA} AND Sen slope < 0) OR (OLS slope 2010–2025 ≤ −{THR} AND OLS slope {R} ≤ −{THR}) OR (share {R} < 0.5 × share {EARLY[0]}–{EARLY[1]} AND OLS slope {R} < 0)"},
        {"Order": 4, "Phase": "Maturity", "Decision rule": "none of the above (stable or non-monotonic share)"}])
    rules.to_csv(os.path.join(TAB, "lifecycle_rules.csv"), index=False)
    section("H. Aturan lifecycle (dievaluasi berurutan, aturan pertama yang terpenuhi dipakai)",
            md_table(rules) + f"\n\nSemua slope dihitung pada **proporsi tahunan** (dokumen topik / dokumen tahun itu; satuan "
            f"prop/thn, {THR} prop/thn = {100*THR:.1f} pp/thn). Tahun {PARTIAL} (parsial) dan dokumen tanpa tahun tidak dipakai. "
            f"Aturan diadopsi dari paket Daffa (keputusan D15). Sensitivitas: (i) ambang ketat ±{THR_TIGHT}; (ii) hanya MK p < {ALPHA}; "
            f"(iii) hanya slope jendela {R} (±{THR_TIGHT}); (iv) aturan v1 perubahan relatif (τ = {TAU}, W = {WINDOW}). "
            f"Kolom 'Agreement' = jumlah varian yang memberi fase sama dengan aturan utama.")
    show = LC[["Model", "Topic", "Top words", "Docs 2010–2025", f"Share {EARLY[0]}–{EARLY[1]} (%)", f"Share {R} (%)",
               "Sen slope (pp/yr)", "MK p", f"OLS slope {R} (pp/yr)", "Phase", "Agreement with alternatives"]]
    section(f"H2. Tren & lifecycle per topik (run acuan seed {REF})", md_table(show))
    alt = LC[["Model", "Topic", "Phase"] + [c for c in LC if c.startswith("Alt: ")]]
    section("H2b. Sensitivitas aturan lifecycle", md_table(alt))
    for mdl, raw in raw_tables.items():
        section(f"H3. Data mentah: jumlah dokumen per topik per tahun ({mdl})", md_table(raw.reset_index().rename(columns={"index": "Topic"})))

    fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 2.9), sharey=False)
    yc = f"OLS slope {R} (pp/yr)"
    for ax, mdl in zip(axs, ["LDA", "BERTopic"]):
        sub = LC[LC.Model == mdl]
        for _, r in sub.iterrows():
            c, mk = PHASE_STYLE[r.Phase]
            ax.scatter(r["Sen slope (pp/yr)"], r[yc], s=18 + 0.3 * r["Docs 2010–2025"],
                       color=c, marker=mk, alpha=0.85, edgecolors="white", linewidths=0.6)
            ax.annotate(r.Topic, (r["Sen slope (pp/yr)"], r[yc]), xytext=(4, 3), textcoords="offset points", fontsize=8)
        for v in (100 * THR, -100 * THR):
            ax.axhline(v, color="#999999", lw=0.7, ls="--")
            ax.axvline(v, color="#999999", lw=0.7, ls="--")
        ax.axvline(0, color="#bbbbbb", lw=0.6)
        ax.axhline(0, color="#bbbbbb", lw=0.6)
        ax.set_title(f"({'a' if mdl == 'LDA' else 'b'}) {mdl}", loc="left")
        ax.set_xlabel("Long-term trend: Sen slope 2010–2025 (pp/yr)")
    axs[0].set_ylabel(f"Recent trend: OLS slope {R} (pp/yr)")
    present = [p for p in PHASE_STYLE if p in set(LC.Phase)]
    handles = [plt.Line2D([], [], color=PHASE_STYLE[p][0], marker=PHASE_STYLE[p][1], ls="", ms=6, label=p) for p in present]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 1.06))
    pass
    fig.tight_layout()
    savefig(fig, "fig_lifecycle.png")

# ── topik run acuan (untuk pelabelan) ───────────────────────────────
if len(TOPW):
    rows = []
    for mdl, col in [("LDA", f"lda_s{REF}"), ("BERTopic", f"bert_s{REF}")]:
        w = TOPW[(TOPW.exp == "main") & (TOPW.run == f"s{REF}") & (TOPW.model == mdl)]
        if not len(w) or col not in A:
            continue
        cnt = A[col].value_counts()
        for k, ws in enumerate(w.iloc[0]["words"]):
            rows.append({"Model": mdl, "Topic": f"{mdl[0]}{k + 1}", "Docs": int(cnt.get(k, 0)),
                         "Label": LABELS.get(mdl, {}).get(str(k + 1), ""), "Top-10 words": ", ".join(ws)})
    tw = pd.DataFrame(rows)
    tw.to_csv(os.path.join(TAB, "topics_reference_run.csv"), index=False)
    section(f"I. Topik run acuan (seed {REF}) — untuk pelabelan", md_table(tw))

# ════════════════════════════════════════════════════════════════════
# J. STABILITAS PARTISI ANTAR-SEED (Major 1: pengaruh keacakan)
# ════════════════════════════════════════════════════════════════════
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score  # noqa: E402


def partition_stability(AA, prefix, seeds, n_boot=2000, rng_seed=0, prob_thr=None):
    cols = [f"{prefix}{s_}" for s_ in seeds if f"{prefix}{s_}" in AA]
    lab = AA[cols].to_numpy().copy()
    if prob_thr is not None:      # hanya dokumen yang penugasannya yakin (prob dominan >= ambang)
        prob = AA[[c.replace("lda_s", "lda_prob_s") for c in cols]].to_numpy()
        lab[prob < prob_thr] = -9
    n = len(cols)
    ari = np.full((n, n), np.nan)
    nmi = np.full((n, n), np.nan)
    for i, j in combinations(range(n), 2):
        m = (lab[:, i] >= 0) & (lab[:, j] >= 0)
        ari[i, j] = ari[j, i] = adjusted_rand_score(lab[m, i], lab[m, j])
        nmi[i, j] = nmi[j, i] = normalized_mutual_info_score(lab[m, i], lab[m, j])
    out = {"n_seeds": n, "n_pairs": n * (n - 1) // 2}
    rng = np.random.default_rng(rng_seed)
    for name, Mx in [("ARI", ari), ("NMI", nmi)]:
        iu = np.triu_indices(n, 1)
        mean = float(np.nanmean(Mx[iu]))
        # jackknife level-seed: buang satu seed beserta semua pasangannya
        jk = []
        for k in range(n):
            keep = [x for x in range(n) if x != k]
            sub = Mx[np.ix_(keep, keep)]
            jk.append(np.nanmean(sub[np.triu_indices(n - 1, 1)]))
        jk = np.array(jk)
        se = float(np.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum()))
        tq = stats.t.ppf(0.975, n - 1)
        # bootstrap level-seed: sampel ulang seed, pasangan seed identik dibuang
        bs = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            vals = [Mx[idx[x], idx[y]] for x, y in combinations(range(n), 2) if idx[x] != idx[y]]
            if vals:
                bs.append(np.mean(vals))
        out.update({f"{name} mean": round(mean, 3), f"{name} min": round(float(np.nanmin(Mx[iu])), 3),
                    f"{name} max": round(float(np.nanmax(Mx[iu])), 3),
                    f"{name} 95% CI (jackknife)": f"[{mean - tq * se:.3f}, {mean + tq * se:.3f}]",
                    f"{name} 95% CI (seed bootstrap)": f"[{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]"})
    return out


SEEDS_ALL = cfg["seeds"]
stab = []
for nm, AA, pfx in [(f"LDA K={K_STAR} (main)", A, "lda_s"), ("BERTopic (main)", A, "bert_s")] + \
        ([("LDA K=4 (alternative)", pd.read_csv(_alt_path), "lda_s")] if os.path.exists(_alt_path) and K_STAR != 4 else []):
    r = partition_stability(AA, pfx, SEEDS_ALL)
    r = {"Model": nm, **r}
    stab.append(r)
    if pfx == "lda_s":
        r = partition_stability(AA, pfx, SEEDS_ALL, prob_thr=0.8)
        stab.append({"Model": nm + ", only docs with dominant-topic prob ≥ 0.8 in both seeds", **r})
ST = pd.DataFrame(stab)
ST.to_csv(os.path.join(TAB, "partition_stability.csv"), index=False)
section("J. Stabilitas partisi dokumen antar-10 seed (ARI / NMI berpasangan, invarian terhadap penomoran topik)",
        md_table(ST) + "\n\nSetiap pasangan seed (45 pasangan) dihitung sekali; ketidakpastian diukur pada level seed "
        "(jackknife leave-one-seed-out, t df = 9; dan bootstrap 2.000 kali atas seed, pasangan seed identik dibuang), "
        "bukan memperlakukan 45 pasangan sebagai sampel independen (menghindari pseudoreplikasi). Dokumen dengan label "
        "< 0 (LDA tanpa token / di luar input BERTopic) dikeluarkan per pasangan. ARI dan NMI dipengaruhi jumlah klaster, "
        "jadi perbandingan langsung antar-model dengan K berbeda harus dibaca hati-hati.")

open(os.path.join(OUT, "HASIL_ANALISIS.md"), "w", encoding="utf-8").write("\n".join(REPORT))
print(f"Selesai. Tabel: {TAB} | Gambar: {FIG} | Ringkasan: {OUT}/HASIL_ANALISIS.md")
