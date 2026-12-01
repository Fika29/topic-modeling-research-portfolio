"""Tahap 3b: analisis penilaian topik oleh pakar (formulir FINAL, 13 topik run referensi seed 42).
Step 3b: analysis of the blinded expert topic ratings (13 topics of the seed-42 reference run).

Input : --ratings  ratings in long format (rater, code, model, topic, interp, relev, useful, label, comment),
                   already unblinded with human_eval_KEY_jangan_dibagikan.csv
        --main     main.jsonl from tahap2_eksperimen.py (per-topic Cv, seed 42)
Output: --out      topic_means.csv, model_comparison.csv, alpha_leave_one_out.csv, per_rater.csv,
                   cv_correlation.csv, rating_distribution.csv (+ summary on stdout)
Tidak ada nilai yang diubah atau diimputasi. / No value is altered or imputed.

    python tahap3b_analisis_penilaian.py \
        --ratings ../expert_evaluation/ratings_anonymized.csv \
        --main ../results/experiments/main.jsonl --out ../expert_evaluation/results
"""
import argparse, json, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import krippendorff

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--ratings", default=str(HERE / "../expert_evaluation/ratings_anonymized.csv"))
ap.add_argument("--main", default=str(HERE / "../results/experiments/main.jsonl"))
ap.add_argument("--out", default=str(HERE / "../expert_evaluation/results"))
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
CRIT = {"interp": "Interpretability", "relev": "Domain relevance", "useful": "Strategic usefulness"}

d = pd.read_csv(args.ratings)
NR = d.rater.nunique(); assert len(d) == NR * 13 and d[list(CRIT)].isin([1, 2, 3, 4, 5]).all().all()
d["overall"] = d[list(CRIT)].mean(axis=1)
C = list(CRIT) + ["overall"]

# ---- Cv per topik (run referensi seed 42) ----
cv = {}
for line in open(args.main):
    r = json.loads(line)
    if str(r.get("seed")) == "42" and r.get("key") in ("LDA_s42", "BERT_s42"):
        pref = "L" if r["model"] == "LDA" else "B"
        vals = r["cv_per_topic_V6"]
        vals = json.loads(vals) if isinstance(vals, str) else vals
        for i, v in enumerate(vals):
            cv[f"{pref}{i + 1}"] = v
assert len(cv) == 13

# ---- level topik ----
t = d.groupby(["topic", "model"])[C].mean().reset_index()
# bulatkan 10 desimal agar rata-rata yang sama persis (mis. 137/30) diperlakukan sebagai nilai kembar,
# tidak bergantung pada urutan penjumlahan floating point / round to 10 dp so exact ties stay ties
t[C] = t[C].round(10)
t["cv"] = t["topic"].map(cv)
order = ["L1", "L2", "L3"] + [f"B{i}" for i in range(1, 11)]
t = t.set_index("topic").loc[order].reset_index()
t.to_csv(OUT / "topic_means.csv", index=False)


def cliffs(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (np.sign(a[:, None] - b[None, :])).mean()


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for rank, i in enumerate(o):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(1, run)
    return adj


# ---- per model ----
rows = []
for c in C:
    L = t.loc[t.model == "LDA", c].values; B = t.loc[t.model == "BERTopic", c].values
    Lr = d.loc[d.model == "LDA", c].values; Br = d.loc[d.model == "BERTopic", c].values
    u = stats.mannwhitneyu(B, L, alternative="two-sided", method="exact")
    # p eksak dengan enumerasi lengkap C(13,3) = 286 pembagian label; benar untuk nilai kembar
    # (method="exact" scipy tidak mengoreksi ties: interp 0,049 vs permutasi 0,059)
    x = np.r_[L, B]; rk = stats.rankdata(x); nB = len(B); mu = len(L) * nB / 2
    def U_b(maskL):
        return rk[~maskL].sum() - nB * (nB + 1) / 2
    m0 = np.r_[np.ones(len(L), bool), np.zeros(nB, bool)]; u0 = U_b(m0); us = []
    for comb in itertools.combinations(range(len(x)), len(L)):
        mk = np.zeros(len(x), bool); mk[list(comb)] = True; us.append(U_b(mk))
    p_perm = float(np.mean(np.abs(np.array(us) - mu) >= abs(u0 - mu) - 1e-9))
    rows.append(dict(criterion=c, p_scipy_exact_noties=u.pvalue,
                     LDA_mean=L.mean(), LDA_sd_topic=L.std(ddof=1), LDA_sd_rating=Lr.std(ddof=1), LDA_median_rating=np.median(Lr),
                     BERT_mean=B.mean(), BERT_sd_topic=B.std(ddof=1), BERT_sd_rating=Br.std(ddof=1), BERT_median_rating=np.median(Br),
                     U=u.statistic, p=p_perm, cliffs_delta=cliffs(B, L)))
m = pd.DataFrame(rows)
m.loc[m.criterion != "overall", "p_holm"] = holm(m.loc[m.criterion != "overall", "p"].values)

# ---- Krippendorff alpha (ordinal), matriks rater x topik ----
def mat(c):
    return d.pivot(index="rater", columns="topic", values=c)[order].values.astype(float)


def alpha_ord(x):
    return krippendorff.alpha(reliability_data=x, level_of_measurement="ordinal")


alphas = {c: alpha_ord(mat(c)) for c in CRIT}
alphas["pooled"] = alpha_ord(np.hstack([mat(c) for c in CRIT]))
# interval alpha sebagai pembanding
alphas_int = {c: krippendorff.alpha(reliability_data=mat(c), level_of_measurement="interval") for c in CRIT}
# bootstrap alpha (resample topik), 2000x
rng = np.random.default_rng(42)
boot = {}
for c in list(CRIT) + ["pooled"]:
    X = np.hstack([mat(k) for k in CRIT]) if c == "pooled" else mat(c)
    vals = []
    for _ in range(2000):
        idx = rng.integers(0, X.shape[1], X.shape[1])
        Xb = X[:, idx]
        if len(np.unique(Xb[~np.isnan(Xb)])) < 2:
            continue
        vals.append(alpha_ord(Xb))
    boot[c] = np.percentile(vals, [2.5, 97.5])
m["alpha_ordinal"] = m.criterion.map(alphas)
m.loc[m.criterion == "overall", "alpha_ordinal"] = alphas["pooled"]
m["alpha_ci_lo"] = m.criterion.map(lambda c: boot["pooled" if c == "overall" else c][0])
m["alpha_ci_hi"] = m.criterion.map(lambda c: boot["pooled" if c == "overall" else c][1])
m["alpha_interval"] = m.criterion.map(alphas_int)
m.to_csv(OUT / "model_comparison.csv", index=False)

# ---- leave-one-rater-out alpha ----
loo = []
for r in sorted(d.rater.unique()):
    dd = d[d.rater != r]
    X = np.hstack([dd.pivot(index="rater", columns="topic", values=c)[order].values.astype(float) for c in CRIT])
    loo.append(dict(dropped=r, alpha_pooled=alpha_ord(X)))
pd.DataFrame(loo).to_csv(OUT / "alpha_leave_one_out.csv", index=False)

# ---- per rater: rata-rata per model ----
pr = d.groupby(["rater", "model"])["overall"].mean().unstack()
pr["BERT_minus_LDA"] = pr["BERTopic"] - pr["LDA"]
pr["rater_mean_all"] = d.groupby("rater")["overall"].mean()
pr.to_csv(OUT / "per_rater.csv")

# ---- korelasi Cv vs penilaian (Spearman, n = 13) ----
cor = []
for c in C:
    rho, p = stats.spearmanr(t["cv"], t[c])
    rhoB, pB = stats.spearmanr(t.loc[t.model == "BERTopic", "cv"], t.loc[t.model == "BERTopic", c])
    cor.append(dict(criterion=c, rho_all=rho, p_all=p, rho_bertopic=rhoB, p_bertopic=pB))
cor = pd.DataFrame(cor); cor.to_csv(OUT / "cv_correlation.csv", index=False)

# ---- distribusi nilai ----
dist = pd.concat([d[c].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0).rename(c) for c in CRIT], axis=1)
dist.to_csv(OUT / "rating_distribution.csv")

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print(t.round(3).to_string(index=False))
print(m.round(4).T.to_string())
print(pd.DataFrame(loo).round(3).to_string(index=False))
print(pr.round(3).to_string())
print(cor.round(3).to_string(index=False))
print(dist.to_string())
print("ceiling share (rating = 5):", round((d[list(CRIT)] == 5).values.mean(), 3))
