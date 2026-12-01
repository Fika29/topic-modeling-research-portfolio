#!/usr/bin/env python
"""
=====================================================================
TAHAP 2 — EKSPERIMEN REVISI  (IJISA PAPER023853-1)
Jalankan di Google Colab atau laptop (BUTUH internet untuk mengunduh
model sentence-transformers dari HuggingFace dan data NLTK).

    python tahap2_eksperimen.py --data data_final.csv --out hasil_tahap2
    python tahap2_eksperimen.py --data data_final.csv --quick      # uji cepat ±10 menit

Hasil ditulis bertahap ke folder --out. Kalau proses terputus, jalankan
perintah yang SAMA lagi: run yang sudah selesai akan dilewati.

Isi eksperimen -> komentar reviewer yang dijawab
---------------------------------------------------------------------
 env        : versi library + hardware .......................... Minor 5
 repro      : cek preprocessing ulang == teks olahan Tahap 0 ..... (sanity)
 ksearch    : LDA K = 2..15 x 10 seed (Cv, NPMI, TD, perplexity) . Minor 11
 main       : LDA K* vs BERTopic, 10 seed, mean ± SD, data
              sebelum/sesudah penyesuaian fair coherence (V0..V6),
              NPMI, Perplexity, Silhouette, outlier sebelum/sesudah
              reduce_outliers, runtime ............................ Major 1(a,b,c,e), 2
 matched    : perbandingan K setara (LDA K=K_bert; BERTopic->K*) .. Major 1 (asimetri K)
 mcs        : sensitivitas HDBSCAN min_cluster_size ............... Major 6
 ablation   : model embedding, UMAP vs PCA, HDBSCAN vs KMeans,
              input title-only vs title+abstract ................. Minor 5, Major 4
 scal       : runtime vs ukuran korpus (25/50/75/100%) ........... Major 7
 humaneval  : formulir penilaian pakar (anonim, Set A/B) ......... Major 1(d)

Semua angka statistik akhir (Wilcoxon, analisis temporal, lifecycle,
grafik 300 dpi) dihitung SETELAH folder hasil diunggah balik.
=====================================================================
"""
import argparse
import hashlib
import json
import os
import platform
import random
import re
import sys
import time
import traceback
import unicodedata
import warnings
from collections import Counter

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import logging  # noqa: E402
logging.getLogger("BERTopic").setLevel(logging.ERROR)

# ════════════════════════════════════════════════════════════════════
# 0. ARGUMEN & KONFIGURASI
# ════════════════════════════════════════════════════════════════════
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data_final.csv")
ap.add_argument("--out", default=None)
ap.add_argument("--quick", action="store_true",
                help="uji cepat: 3 seed, K=2..8, varian dikurangi")
ap.add_argument("--dry-run", action="store_true",
                help="HANYA untuk menguji kode tanpa internet: embedding TF-IDF+SVD "
                     "dan lemmatizer cadangan. Angkanya TIDAK boleh dipakai di naskah.")
ap.add_argument("--only", default="all",
                help="daftar eksperimen dipisah koma, mis. 'ksearch,main'")
ap.add_argument("--local-models", default=None,
                help="folder berisi subfolder model sentence-transformers (mis. all-MiniLM-L6-v2/); "
                     "dipakai bila tidak ada akses HuggingFace")
ap.add_argument("--lda-kmin", type=int, default=3,
                help="mode auto: K* = K dengan rata-rata Cv tertinggi di antara K >= kmin "
                     "(K=2 dikecualikan a priori: pembagian biner tidak merepresentasikan portofolio riset)")
ap.add_argument("--lda-k-rule", default=None,
                help="alasan pemilihan K bila --lda-k diisi manual (dicatat di k_selected.json)")
ap.add_argument("--lda-alt-k", type=int, default=4,
                help="eksperimen 'ldaalt': K alternatif LDA yang dilaporkan di samping K* (10 seed, metrik lengkap)")
ap.add_argument("--lda-k", default="auto",
                help="'auto' = K dengan rata-rata Cv tertinggi di ksearch, atau angka")
args = ap.parse_args()

QUICK = args.quick or args.dry_run
OUT = args.out or ("hasil_tahap2_DRYRUN" if args.dry_run else
                   "hasil_tahap2_quick" if args.quick else "hasil_tahap2")
os.makedirs(OUT, exist_ok=True)
CACHE = os.path.join(OUT, "_cache")
os.makedirs(CACHE, exist_ok=True)

SEEDS = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]
if QUICK:
    SEEDS = SEEDS[:3]
REF_SEED = 42                      # run acuan untuk analisis temporal & human eval
TOP_N = 10                         # jumlah kata per topik, SAMA untuk kedua model
K_RANGE = list(range(2, 9 if QUICK else 16))

CFG = {
    "seeds": SEEDS,
    "top_n_words": TOP_N,
    "lda": {
        "library": "gensim.models.LdaModel",
        "inference": "online variational Bayes (Hoffman et al., 2010)",
        "alpha": "auto (asymmetric, learned from data)",
        "eta": "auto (learned from data)",
        "passes": 20, "iterations": 50, "chunksize": 2000, "update_every": 1,
        "dictionary_filter": {"no_below": 3, "no_above": 0.5},
        "k_search_range": [K_RANGE[0], K_RANGE[-1]],
        "k_selection_rule": "K with the highest mean Cv (shared reference, V6) across 10 seeds among K=3..15; "
                            "K=2 excluded a priori because a binary split cannot represent a research portfolio "
                            "(rule fixed before the final run; the global maximum is also reported)",
    },
    "bertopic": {
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2 (384-d)",
        "umap": {"n_neighbors": 15, "n_components": 5, "min_dist": 0.0, "metric": "cosine"},
        "hdbscan": {"min_cluster_size": "floor(n_docs/30)", "min_samples": 3,
                    "metric": "euclidean", "cluster_selection_method": "eom"},
        "vectorizer": {"type": "CountVectorizer", "ngram_range": [1, 2], "min_df": 2,
                       "stop_words": "NLTK English + sklearn English + generic academic list"},
        "ctfidf": {"bm25_weighting": True, "reduce_frequent_words": True},
        "outlier_reduction": "reduce_outliers(strategy='c-tf-idf') then update_topics()",
    },
    "evaluation": {
        "coherence_final": "C_v, gensim CoherenceModel, shared reference corpus "
                           "(title_clean_bertopic -> lowercase, digits/punctuation removed, "
                           "WordNet-lemmatized); topic words lemmatized, multi-word phrases "
                           "split into unigrams, first 10 unique unigrams per topic (V6)",
        "npmi": "C_NPMI, same setup as V6",
        "diversity_final": "unique unigrams / (K x 10) on the V6 word lists",
        "silhouette": "BERTopic: UMAP space (euclidean); both models: SBERT space (cosine) "
                      "on the common document set",
        "perplexity": "LDA only; 2^(-per-word bound), in-sample and held-out (80/20 split)",
    },
    "temporal": {"full_years": [2010, 2025], "partial_year": 2026,
                 "documents_without_year": "used for modeling, excluded from temporal analysis"},
    "dry_run": bool(args.dry_run), "quick": bool(QUICK),
}

EMB_PRIMARY = "sentence-transformers/all-MiniLM-L6-v2"
EMB_ABLATION = ["sentence-transformers/all-MiniLM-L12-v2",
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"]

ONLY = None if args.only == "all" else set(s.strip() for s in args.only.split(","))


def want(name):
    return ONLY is None or name in ONLY


def log(msg):
    stamp = time.strftime("%H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)
    with open(os.path.join(OUT, "run.log"), "a", encoding="utf-8") as f:
        f.write(f"[{stamp}] {msg}\n")


def log_error(where):
    tb = traceback.format_exc()
    log(f"!! ERROR di {where} — lanjut ke eksperimen berikutnya. Detail di errors.log")
    with open(os.path.join(OUT, "errors.log"), "a", encoding="utf-8") as f:
        f.write(f"===== {time.ctime()} | {where}\n{tb}\n")


# ── checkpoint sederhana: satu file JSONL per eksperimen ──────────────
def _read_jsonl(p):
    """Baca JSONL; baris terpotong (proses dihentikan saat menulis) dilewati."""
    out = []
    if not os.path.exists(p):
        return out
    with open(p, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                try:
                    out.append(json.loads(l))
                except json.JSONDecodeError:
                    pass
    return out


def done_keys(name):
    return {r["key"] for r in _read_jsonl(os.path.join(OUT, f"{name}.jsonl"))}


def save_rec(name, rec):
    p = os.path.join(OUT, f"{name}.jsonl")
    # pastikan file diakhiri newline (kalau baris terakhir terpotong)
    if os.path.exists(p) and os.path.getsize(p) > 0:
        with open(p, "rb") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                with open(p, "a", encoding="utf-8") as g:
                    g.write("\n")
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=_json_default) + "\n")
        f.flush()


def load_recs(name):
    return _read_jsonl(os.path.join(OUT, f"{name}.jsonl"))


def save_csv_atomic(frame, path):
    tmp = path + ".tmp"
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def set_seed(s):
    random.seed(s)
    np.random.seed(s)


T_START = time.time()
log(f"=== TAHAP 2 mulai | out={OUT} | quick={QUICK} | dry_run={args.dry_run} | seeds={SEEDS}")
if args.dry_run:
    log("!! DRY-RUN: angka hasil hanya untuk menguji kode, JANGAN dipakai di naskah.")

# ════════════════════════════════════════════════════════════════════
# 1. NLP: SALINAN PERSIS fungsi dari preprocessing.py
# ════════════════════════════════════════════════════════════════════
STOPWORDS_GENERIC_ACADEMIC = {
    "study", "paper", "research", "approach", "method", "methods",
    "using", "based", "proposed", "case", "results", "new", "used",
}


def init_nltk(dry):
    try:
        import nltk
        for p in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
            nltk.download(p, quiet=True)
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        from nltk.tokenize import word_tokenize
        sw = set(stopwords.words("english"))
        lem = WordNetLemmatizer()
        assert lem.lemmatize("systems") == "system"
        word_tokenize("a quick test")
        return sw, lem.lemmatize, word_tokenize, "nltk " + nltk.__version__
    except Exception as e:
        if not dry:
            raise RuntimeError(f"NLTK gagal disiapkan (cek koneksi internet): {e}")
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        return (set(ENGLISH_STOP_WORDS), (lambda w: w),
                (lambda t: re.findall(r"\w+", t)), "FALLBACK (dry-run)")


NLTK_SW, LEMMA, TOKENIZE, NLP_BACKEND = init_nltk(args.dry_run)
ALL_STOPWORDS = NLTK_SW | STOPWORDS_GENERIC_ACADEMIC
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS  # noqa: E402
BERT_STOPWORDS = sorted(set(ALL_STOPWORDS) | set(ENGLISH_STOP_WORDS))
log(f"NLP backend: {NLP_BACKEND}")


def clean_text_basic(text):
    if not text or str(text).strip() in ["-", "nan", ""]:
        return ""
    text = unicodedata.normalize("NFKD", str(text))
    text = text.encode("ascii", "ignore").decode("utf-8")
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_for_lda(text):
    text = clean_text_basic(text)
    if not text:
        return ""
    tokens = TOKENIZE(text)
    tokens = [t for t in tokens if t not in ALL_STOPWORDS and len(t) >= 3]
    tokens = [LEMMA(t) for t in tokens]
    return " ".join(tokens)


def preprocess_for_bertopic(text):
    if not text or str(text).strip() in ["-", "nan", ""]:
        return ""
    text = unicodedata.normalize("NFKD", str(text))
    text = text.encode("ascii", "ignore").decode("utf-8")
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^\w\s\.,\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ════════════════════════════════════════════════════════════════════
# 2. DATA
# ════════════════════════════════════════════════════════════════════
df = pd.read_csv(args.data, encoding="utf-8").reset_index(drop=True)
df["doc_id"] = np.arange(len(df))
df["title_clean_lda"] = df["title_clean_lda"].fillna("").astype(str)
df["title_clean_bertopic"] = df["title_clean_bertopic"].fillna("").astype(str)
N_DOCS = len(df)
BERT_MASK = df["title_clean_bertopic"].str.strip().str.len() > 5     # aturan lama
LDA_TOK = [t.split() for t in df["title_clean_lda"]]
LDA_TOK = [[w for w in t if w not in ALL_STOPWORDS] for t in LDA_TOK]  # seperti lda_modeling.py
BERT_IDX = df.index[BERT_MASK].to_numpy()
BERT_DOCS = df.loc[BERT_MASK, "title_clean_bertopic"].tolist()
MCS_RULE = max(3, len(BERT_DOCS) // 30)
CFG["bertopic"]["hdbscan"]["min_cluster_size_value"] = MCS_RULE
CFG["data"] = {"file": os.path.basename(args.data), "n_docs": N_DOCS,
               "n_docs_bertopic": len(BERT_DOCS),
               "n_docs_dropped_bertopic_len_le_5": int((~BERT_MASK).sum())}
with open(os.path.join(OUT, "config_used.json"), "w", encoding="utf-8") as f:
    json.dump(CFG, f, indent=2, ensure_ascii=False)
log(f"Data: {N_DOCS} dokumen | BERTopic: {len(BERT_DOCS)} | min_cluster_size(rule)={MCS_RULE}")

# ── korpus referensi coherence (dipakai SAMA untuk kedua model) ───────
REF_TEXTS = df["title_clean_bertopic"].tolist()
from gensim.corpora import Dictionary  # noqa: E402
from gensim.models import CoherenceModel, LdaModel  # noqa: E402

REF = {}
_r = [[w.lower().strip() for w in t.split() if w.strip()] for t in REF_TEXTS]
REF["split"] = _r                                                     # sebelum koreksi
REF["split_lemma"] = [[LEMMA(w) for w in d] for d in _r]              # ver3.0
REF["clean_lemma"] = [[LEMMA(w) for w in clean_text_basic(t).split()] for t in REF_TEXTS]  # koreksi baru
REF_DICT = {k: Dictionary(v) for k, v in REF.items()}

# korpus "native" BERTopic: tokenizer vectorizer BERTopic (unigram)
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402
_an = CountVectorizer(stop_words=BERT_STOPWORDS, ngram_range=(1, 1)).build_analyzer()
BERT_NATIVE_TEXTS = [_an(d) for d in BERT_DOCS]
BERT_NATIVE_DICT = Dictionary(BERT_NATIVE_TEXTS)


# ════════════════════════════════════════════════════════════════════
# 3. METRIK
# ════════════════════════════════════════════════════════════════════
def tw_raw(topics):
    return [[w.lower() for w in t if w] for t in topics]


def tw_lemma_phrase(topics):         # perilaku lama: frasa dilemmatize utuh
    return [[LEMMA(w.lower().strip()) for w in t if w] for t in topics]


def _split(topics, lemma, cap=None):
    out = []
    for t in topics:
        seen, uni = set(), []
        for ph in t:
            for w in str(ph).split():
                w = LEMMA(w.lower().strip()) if lemma else w.lower().strip()
                if w and w not in seen:
                    seen.add(w)
                    uni.append(w)
        out.append(uni[:cap] if cap else uni)
    return out


def coherence(topic_words, texts, dictionary, measure="c_v"):
    """Kembalikan (skor rata-rata, skor per topik, coverage kata topik)."""
    total = sum(len(t) for t in topic_words)
    cleaned = [[w for w in t if w in dictionary.token2id] for t in topic_words]
    kept = sum(len(c) for c in cleaned)
    usable = [c for c in cleaned if len(c) >= 2]
    if not usable:
        return float("nan"), [], (kept / total if total else 0.0)
    cm = CoherenceModel(topics=usable, texts=texts, dictionary=dictionary,
                        coherence=measure, processes=1)
    per = [float(x) for x in cm.get_coherence_per_topic()]
    return float(np.mean(per)), per, (kept / total if total else 0.0)


def diversity(topic_words):
    flat = [w for t in topic_words for w in t]
    return len(set(flat)) / len(flat) if flat else float("nan")


def eval_topics(words, native_texts=None, native_dict=None, full=True):
    """Semua varian coherence + diversity untuk satu set topik."""
    r = {}
    final_words = _split(words, lemma=True, cap=TOP_N)
    r["cv_V6_final"], per, r["cov_V6"] = coherence(final_words, REF["clean_lemma"], REF_DICT["clean_lemma"])
    r["cv_per_topic_V6"] = per
    r["npmi_final"], _, _ = coherence(final_words, REF["clean_lemma"], REF_DICT["clean_lemma"], "c_npmi")
    r["td_final"] = diversity(final_words)
    r["td_raw"] = diversity(tw_raw(words))
    r["n_unigrams_per_topic_V6"] = [len(t) for t in final_words]
    if full:
        r["cv_V1_noLemma_noSplit"], _, r["cov_V1"] = coherence(tw_raw(words), REF["split"], REF_DICT["split"])
        r["cv_V2_lemma_only"], _, r["cov_V2"] = coherence(tw_lemma_phrase(words), REF["split_lemma"], REF_DICT["split_lemma"])
        r["cv_V3_split_only"], _, r["cov_V3"] = coherence(_split(words, lemma=False), REF["split"], REF_DICT["split"])
        r["cv_V4_ver3"], _, r["cov_V4"] = coherence(_split(words, lemma=True), REF["split_lemma"], REF_DICT["split_lemma"])
        r["cv_V5_cleanRef"], _, r["cov_V5"] = coherence(_split(words, lemma=True), REF["clean_lemma"], REF_DICT["clean_lemma"])
        if native_texts is not None:
            r["cv_V0_native"], _, r["cov_V0"] = coherence(_split(words, lemma=False), native_texts, native_dict)
    return r


def silhouette(X, labels, metric="euclidean"):
    from sklearn.metrics import silhouette_score
    labels = np.asarray(labels)
    m = labels != -1
    if m.sum() < 3 or len(set(labels[m])) < 2:
        return float("nan")
    return float(silhouette_score(X[m], labels[m], metric=metric))


# ════════════════════════════════════════════════════════════════════
# 4. MODEL
# ════════════════════════════════════════════════════════════════════
def lda_corpus(tokenized):
    d = Dictionary(tokenized)
    d.filter_extremes(no_below=3, no_above=0.5)
    return d, [d.doc2bow(t) for t in tokenized]


def run_lda(dictionary, corpus, K, seed):
    set_seed(seed)
    t0 = time.perf_counter()
    m = LdaModel(corpus=corpus, id2word=dictionary, num_topics=K, random_state=seed,
                 passes=20, iterations=50, chunksize=2000, update_every=1,
                 alpha="auto", eta="auto", eval_every=None)
    fit_s = time.perf_counter() - t0
    words = [[w for w, _ in m.show_topic(k, topn=TOP_N)] for k in range(K)]
    dom, prob = [], []
    for bow in corpus:
        if len(bow) == 0:          # semua token terbuang oleh filter_extremes:
            dom.append(-1)         # distribusinya seragam -> tidak di-assign
            prob.append(np.nan)
            continue
        dist = m.get_document_topics(bow, minimum_probability=0)
        k, p = max(dist, key=lambda x: x[1])
        dom.append(k)
        prob.append(p)
    return {"model": m, "words": words, "topics": np.array(dom), "prob": np.array(prob),
            "fit_s": fit_s, "n_empty_bow": int(sum(len(b) == 0 for b in corpus))}


def perplexity(m, corpus):
    return float(np.exp2(-m.log_perplexity(corpus)))


def heldout_perplexity(tokenized, K, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(tokenized))
    cut = int(0.8 * len(idx))
    tr = [tokenized[i] for i in idx[:cut]]
    te = [tokenized[i] for i in idx[cut:]]
    d, ctr = lda_corpus(tr)
    cte = [d.doc2bow(t) for t in te]
    m = run_lda(d, ctr, K, seed)["model"]
    return perplexity(m, cte)


_EMB_CACHE = {}
_ST = {}


def load_st(model_name):
    """Muat model sentence-transformers dari folder lokal (--local-models) bila ada,
    selain itu dari HuggingFace Hub."""
    if model_name in _ST:
        return _ST[model_name]
    from sentence_transformers import SentenceTransformer
    src = model_name
    if args.local_models:
        cand = os.path.join(args.local_models, model_name.split("/")[-1])
        if os.path.isdir(cand):
            src = cand
    log(f"memuat model embedding dari: {src}")
    _ST[model_name] = SentenceTransformer(src)
    return _ST[model_name]


def embed(model_name, docs):
    key = hashlib.md5(("\n".join(docs) + model_name + str(args.dry_run)).encode()).hexdigest()[:12]
    path = os.path.join(CACHE, f"emb_{model_name.split('/')[-1]}_{key}.npy")
    if key in _EMB_CACHE:
        return _EMB_CACHE[key]
    if os.path.exists(path):
        e = np.load(path)
        meta = json.load(open(path + ".json"))
        _EMB_CACHE[key] = (e, meta["encode_s"])
        return _EMB_CACHE[key]
    t0 = time.perf_counter()
    if args.dry_run:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        X = TfidfVectorizer(min_df=1).fit_transform(docs)
        nc = min(384, X.shape[1] - 1, X.shape[0] - 1)
        e = TruncatedSVD(n_components=nc, random_state=abs(hash(model_name)) % 1000).fit_transform(X)
        e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)
    else:
        st = load_st(model_name)
        e = st.encode(docs, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    enc_s = time.perf_counter() - t0
    np.save(path, e)
    json.dump({"encode_s": enc_s, "model": model_name, "n": len(docs)}, open(path + ".json", "w"))
    _EMB_CACHE[key] = (e, enc_s)
    return e, enc_s


def bertopic_words(tm):
    out = []
    for t in sorted(k for k in tm.get_topics().keys() if k != -1):
        out.append([w for w, _ in tm.get_topic(t)[:TOP_N] if w])
    return out


def run_bertopic(docs, emb, seed, mcs, dimred="umap", cluster="hdbscan",
                 reduce_out=True, nr_topics=None, kmeans_k=10, bm25=True, ngram=(1, 2)):
    from bertopic import BERTopic
    from bertopic.vectorizers import ClassTfidfTransformer
    from hdbscan import HDBSCAN
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from umap import UMAP
    set_seed(seed)
    dr = (UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed)
          if dimred == "umap" else PCA(n_components=5, random_state=seed))
    cl = (HDBSCAN(min_cluster_size=mcs, min_samples=3, metric="euclidean",
                  cluster_selection_method="eom", prediction_data=True)
          if cluster == "hdbscan" else KMeans(n_clusters=kmeans_k, random_state=seed, n_init=10))
    vec = CountVectorizer(stop_words=BERT_STOPWORDS, min_df=2, ngram_range=ngram)
    ctf = ClassTfidfTransformer(reduce_frequent_words=True, bm25_weighting=bm25)
    tm = BERTopic(embedding_model=None, umap_model=dr, hdbscan_model=cl,
                  vectorizer_model=vec, ctfidf_model=ctf, top_n_words=TOP_N,
                  calculate_probabilities=False, verbose=False)
    logging.getLogger("BERTopic").setLevel(logging.ERROR)   # BERTopic() mereset level ke WARNING
    t0 = time.perf_counter()
    fit_fallback = False
    try:
        topics, _ = tm.fit_transform(docs, embeddings=emb)
    except ValueError:
        # clustering menghasilkan sangat sedikit klaster -> min_df=2 (level topik)
        # mengosongkan kosakata; ulangi dengan min_df=1 dan catat
        fit_fallback = True
        vec = CountVectorizer(stop_words=BERT_STOPWORDS, min_df=1, ngram_range=ngram)
        tm = BERTopic(embedding_model=None, umap_model=dr, hdbscan_model=cl,
                      vectorizer_model=vec, ctfidf_model=ctf, top_n_words=TOP_N,
                      calculate_probabilities=False, verbose=False)
        logging.getLogger("BERTopic").setLevel(logging.ERROR)
        topics, _ = tm.fit_transform(docs, embeddings=emb)
    fit_s = time.perf_counter() - t0
    topics = np.array(topics)
    # ruang tereduksi yang benar-benar dipakai clustering
    raw = getattr(tm.hdbscan_model, "_raw_data", None)
    reduced = np.asarray(raw) if raw is not None else tm.umap_model.transform(emb)
    res = {"tm": tm, "fit_s": fit_s, "reduced": reduced, "min_df_fallback_fit": fit_fallback,
           "n_clusters_raw": int(len(set(topics.tolist()) - {-1})),
           "outliers_before": int((topics == -1).sum()),
           "topics_before": topics.copy(), "words_before": bertopic_words(tm)}
    if reduce_out and cluster == "hdbscan" and res["outliers_before"] > 0 and res["n_clusters_raw"] > 0:
        t1 = time.perf_counter()
        new = tm.reduce_outliers(docs, topics.tolist(), strategy="c-tf-idf")
        tm.update_topics(docs, topics=new, top_n_words=TOP_N,
                         vectorizer_model=vec, ctfidf_model=ctf)
        topics = np.array(new)
        res["reduce_s"] = time.perf_counter() - t1
    res["min_df_fallback"] = False
    if nr_topics:
        # BERTopic menghitung slot topik -1 di dalam nr_topics bila model
        # pernah punya outlier (atribut _outliers), meskipun -1 sudah habis
        # setelah reduce_outliers -> tambahkan slot itu agar hasilnya tepat K.
        target = nr_topics + int(tm._outliers)
        try:
            tm.reduce_topics(docs, nr_topics=target)
        except ValueError:
            # min_df=2 dihitung di level topik; dengan sangat sedikit topik
            # semua kata bisa terbuang -> ulangi dengan min_df=1 (dicatat).
            tm.vectorizer_model.min_df = 1
            tm.reduce_topics(docs, nr_topics=target)
            res["min_df_fallback"] = True
        topics = np.array(tm.topics_)
    res["topics"] = topics
    res["words"] = bertopic_words(tm)
    res["n_topics"] = len(res["words"])
    res["outliers_after"] = int((topics == -1).sum())
    return res


def mean_sd(vals):
    v = np.array([x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))], float)
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)) if len(v) else (np.nan, np.nan, 0)


# ════════════════════════════════════════════════════════════════════
# 5. EKSPERIMEN
# ════════════════════════════════════════════════════════════════════
# ── 5.0 env ───────────────────────────────────────────────────────────
if want("env"):
    try:
        import importlib
        info = {"python": sys.version, "platform": platform.platform(),
                "processor": platform.processor(), "cpu_count": os.cpu_count()}
        try:
            with open("/proc/cpuinfo") as f:
                info["cpu_model"] = next(l.split(":")[1].strip() for l in f if "model name" in l)
        except Exception:
            pass
        try:
            import psutil
            info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 2)
        except Exception:
            pass
        try:
            import torch
            info["torch"] = torch.__version__
            info["cuda_available"] = bool(torch.cuda.is_available())
            if torch.cuda.is_available():
                info["gpu"] = torch.cuda.get_device_name(0)
        except Exception:
            info["torch"] = "not installed"
        libs = {}
        for lib in ["numpy", "pandas", "scipy", "sklearn", "gensim", "bertopic", "umap",
                    "hdbscan", "sentence_transformers", "nltk", "transformers"]:
            try:
                libs[lib] = importlib.import_module(lib).__version__
            except Exception:
                libs[lib] = "n/a"
        info["libraries"] = libs
        info["nlp_backend"] = NLP_BACKEND
        json.dump(info, open(os.path.join(OUT, "env.json"), "w"), indent=2)
        log(f"env: {info.get('cpu_model', '?')} | RAM {info.get('ram_gb', '?')} GB | GPU {info.get('gpu', '-')}")
    except Exception:
        log_error("env")

# ── 5.1 repro: preprocessing ulang harus sama dengan teks Tahap 0 ────
if want("repro"):
    try:
        re_lda = df["combined_text_en"].apply(preprocess_for_lda)
        re_bt = df["combined_text_en"].apply(preprocess_for_bertopic)
        rep = {"lda_match_rate": float((re_lda == df["title_clean_lda"]).mean()),
               "bertopic_match_rate": float((re_bt == df["title_clean_bertopic"]).mean()),
               "n": N_DOCS}
        mism = df.loc[re_lda != df["title_clean_lda"], ["doc_id", "title_clean_lda"]].copy()
        mism["reprocessed"] = re_lda[re_lda != df["title_clean_lda"]]
        mism.head(50).to_csv(os.path.join(OUT, "repro_mismatch_sample.csv"), index=False)
        json.dump(rep, open(os.path.join(OUT, "repro_check.json"), "w"), indent=2)
        log(f"repro: LDA match {rep['lda_match_rate']:.3f} | BERTopic match {rep['bertopic_match_rate']:.3f}")
    except Exception:
        log_error("repro")

LDA_DICT, LDA_CORPUS = lda_corpus(LDA_TOK)
CFG["data"]["lda_vocab_after_filter"] = len(LDA_DICT)
log(f"LDA vocab setelah filter_extremes: {len(LDA_DICT)}")

# ── 5.2 ksearch ───────────────────────────────────────────────────────
if want("ksearch"):
    try:
        done = done_keys("ksearch")
        todo = [(k, s) for k in K_RANGE for s in SEEDS if f"K{k}_s{s}" not in done]
        log(f"ksearch: {len(todo)} run tersisa (K={K_RANGE[0]}..{K_RANGE[-1]} x {len(SEEDS)} seed)")
        for i, (k, s) in enumerate(todo, 1):
            r = run_lda(LDA_DICT, LDA_CORPUS, k, s)
            ev = eval_topics(r["words"], full=False)
            nat, _, _ = coherence(r["words"], LDA_TOK, LDA_DICT)
            save_rec("ksearch", {"key": f"K{k}_s{s}", "K": k, "seed": s,
                                 "cv_native": nat, "cv_V6_final": ev["cv_V6_final"],
                                 "npmi_final": ev["npmi_final"], "td_final": ev["td_final"],
                                 "perplexity_in": perplexity(r["model"], LDA_CORPUS),
                                 "fit_s": r["fit_s"]})
            if i % 10 == 0 or i == len(todo):
                log(f"  ksearch {i}/{len(todo)}")
    except Exception:
        log_error("ksearch")

# pilih K*
K_STAR = None
ks = pd.DataFrame(load_recs("ksearch"))
if len(ks):
    g = ks.groupby("K")["cv_V6_final"].agg(["mean", "std", "count"]).reset_index()
    g.to_csv(os.path.join(OUT, "ksearch_summary.csv"), index=False)
    if args.lda_k == "auto":
        gg = g[g["K"] >= args.lda_kmin]
        K_STAR = int(gg.loc[gg["mean"].idxmax(), "K"])
if args.lda_k != "auto":
    K_STAR = int(args.lda_k)
if K_STAR is None:
    K_STAR = 4
    log("!! ksearch belum ada — K* sementara = 4 (jalankan ksearch untuk memilih K secara sah)")
if args.lda_k != "auto":
    prev = {}
    _kp = os.path.join(OUT, "k_selected.json")
    if os.path.exists(_kp):
        prev = json.load(open(_kp))
    keep_prev = (not args.lda_k_rule) and prev.get("K_star") == K_STAR and prev.get("rule")
    CFG["lda"]["k_selection_rule"] = prev["rule"] if keep_prev else (args.lda_k_rule or f"manual: K={K_STAR}")
json.dump({"K_star": K_STAR, "rule": CFG["lda"]["k_selection_rule"],
           "auto_argmax_K": (int(pd.read_csv(os.path.join(OUT, "ksearch_summary.csv")).sort_values("mean").iloc[-1]["K"])
                             if os.path.exists(os.path.join(OUT, "ksearch_summary.csv")) else None)},
          open(os.path.join(OUT, "k_selected.json"), "w"), indent=2)
log(f"K* (LDA) = {K_STAR}")

EMB, ENC_S = embed(EMB_PRIMARY, BERT_DOCS)
log(f"embedding {EMB_PRIMARY}: {EMB.shape}, encode {ENC_S:.1f}s")
COMMON = BERT_IDX            # dokumen yang dipakai kedua model (untuk silhouette SBERT)


def save_topics(exp, key, model, words, extra=None):
    rec = {"key": f"{exp}|{key}|{model}", "exp": exp, "run": key, "model": model, "words": words}
    if extra:
        rec.update(extra)
    save_rec("topics", rec)


# ── 5.3 main ──────────────────────────────────────────────────────────
if want("main"):
    try:
        done = done_keys("main")
        assign_path = os.path.join(OUT, "assignments_main.csv")
        assign = (pd.read_csv(assign_path) if os.path.exists(assign_path)
                  else df[["doc_id", "year", "in_temporal", "partial_year", "no_year"]].copy())
        for s in SEEDS:
            if f"LDA_s{s}" not in done:
                r = run_lda(LDA_DICT, LDA_CORPUS, K_STAR, s)
                ev = eval_topics(r["words"], LDA_TOK, LDA_DICT, full=True)
                ev["sil_sbert"] = silhouette(EMB, r["topics"][COMMON], "cosine")
                ev.update({"key": f"LDA_s{s}", "model": "LDA", "seed": s, "n_topics": K_STAR, "K": K_STAR,
                           "perplexity_in": perplexity(r["model"], LDA_CORPUS),
                           "perplexity_heldout": heldout_perplexity(LDA_TOK, K_STAR, s),
                           "fit_s": r["fit_s"], "n_empty_bow": r["n_empty_bow"],
                           "doc_counts": Counter(r["topics"].tolist()),
                           "n_unassigned": int((r["topics"] == -1).sum()),
                           "min_dominant_prob": float(np.nanmin(r["prob"]))})
                save_rec("main", ev)
                save_topics("main", f"s{s}", "LDA", r["words"])
                assign[f"lda_s{s}"] = r["topics"]
                assign[f"lda_prob_s{s}"] = np.round(r["prob"], 4)
                save_csv_atomic(assign, assign_path)
                log(f"  main LDA s{s}: Cv={ev['cv_V6_final']:.4f} TD={ev['td_final']:.3f}")
            if f"BERT_s{s}" not in done:
                b = run_bertopic(BERT_DOCS, EMB, s, MCS_RULE)
                ev = eval_topics(b["words"], BERT_NATIVE_TEXTS, BERT_NATIVE_DICT, full=True)
                evb = eval_topics(b["words_before"], full=False)       # tanpa reduce_outliers
                ev.update({"key": f"BERT_s{s}", "model": "BERTopic", "seed": s,
                           "n_topics": b["n_topics"],
                           "outliers_before": b["outliers_before"],
                           "outliers_before_pct": 100 * b["outliers_before"] / len(BERT_DOCS),
                           "outliers_after": b["outliers_after"],
                           "sil_umap": silhouette(b["reduced"], b["topics"]),
                           "sil_umap_before_reduction": silhouette(b["reduced"], b["topics_before"]),
                           "sil_sbert": silhouette(EMB, b["topics"], "cosine"),
                           "noReduce_cv_V6": evb["cv_V6_final"], "noReduce_td_final": evb["td_final"],
                           "noReduce_npmi": evb["npmi_final"],
                           "fit_s": b["fit_s"], "reduce_s": b.get("reduce_s", 0.0),
                           "encode_s": ENC_S,
                           "doc_counts": Counter(b["topics"].tolist())})
                save_rec("main", ev)
                save_topics("main", f"s{s}", "BERTopic", b["words"])
                col = np.full(N_DOCS, -2)            # -2 = tidak masuk input BERTopic
                col[BERT_IDX] = b["topics"]
                assign[f"bert_s{s}"] = col
                save_csv_atomic(assign, assign_path)
                if s == REF_SEED:
                    try:
                        b["tm"].get_topic_info().to_csv(os.path.join(OUT, "bertopic_topic_info_ref.csv"), index=False)
                    except Exception:
                        pass
                log(f"  main BERT s{s}: K={b['n_topics']} Cv={ev['cv_V6_final']:.4f} "
                    f"TD={ev['td_final']:.3f} outlier {b['outliers_before']}->{b['outliers_after']}")
    except Exception:
        log_error("main")

# modus jumlah topik BERTopic (untuk perbandingan K setara)
_m = [r for r in load_recs("main") if r["model"] == "BERTopic"]
K_BERT = Counter(r["n_topics"] for r in _m).most_common(1)[0][0] if _m else 10

# ── 5.4 matched ───────────────────────────────────────────────────────
if want("matched"):
    try:
        done = done_keys("matched")
        for s in SEEDS:
            key = f"LDA_K{K_BERT}_s{s}"
            if key not in done and K_BERT != K_STAR:
                r = run_lda(LDA_DICT, LDA_CORPUS, K_BERT, s)
                ev = eval_topics(r["words"], full=False)
                ev.update({"key": key, "config": f"LDA K={K_BERT} (= modal BERTopic K)",
                           "model": "LDA", "seed": s, "n_topics": K_BERT,
                           "sil_sbert": silhouette(EMB, r["topics"][COMMON], "cosine"),
                           "perplexity_in": perplexity(r["model"], LDA_CORPUS)})
                save_rec("matched", ev)
                save_topics("matched", key, "LDA", r["words"])
            key = f"BERT_to{K_STAR}_s{s}"
            if key not in done:
                b = run_bertopic(BERT_DOCS, EMB, s, MCS_RULE, nr_topics=K_STAR)
                ev = eval_topics(b["words"], full=False)
                ev.update({"key": key, "config": f"BERTopic reduced to K={K_STAR} (= LDA K*)",
                           "model": "BERTopic", "seed": s, "n_topics": b["n_topics"],
                           "min_df_fallback": b["min_df_fallback"],
                           "sil_sbert": silhouette(EMB, b["topics"], "cosine")})
                save_rec("matched", ev)
                save_topics("matched", key, "BERTopic", b["words"])
        log(f"matched selesai (LDA K={K_BERT}; BERTopic->{K_STAR})")
    except Exception:
        log_error("matched")

# ── 5.5 mcs ───────────────────────────────────────────────────────────
if want("mcs"):
    try:
        grid = sorted(set([30, MCS_RULE, 50] if QUICK else [20, 30, MCS_RULE, 50, 80]))
        done = done_keys("mcs")
        for m in grid:
            for s in SEEDS:
                key = f"mcs{m}_s{s}"
                if key in done:
                    continue
                b = run_bertopic(BERT_DOCS, EMB, s, m)
                ev = eval_topics(b["words"], full=False)
                ev.update({"key": key, "min_cluster_size": m, "seed": s, "n_topics": b["n_topics"],
                           "outliers_before_pct": 100 * b["outliers_before"] / len(BERT_DOCS),
                           "sil_umap": silhouette(b["reduced"], b["topics"])})
                save_rec("mcs", ev)
            log(f"  mcs={m} selesai")
    except Exception:
        log_error("mcs")

# ── 5.5b LDA K alternatif (dilaporkan transparan di samping K*) ─────
if want("ldaalt"):
    try:
        KA = args.lda_alt_k
        name = f"main_lda_K{KA}"
        done = done_keys(name)
        ap_alt = os.path.join(OUT, f"assignments_lda_K{KA}.csv")
        assign_alt = (pd.read_csv(ap_alt) if os.path.exists(ap_alt)
                      else df[["doc_id", "year", "in_temporal", "partial_year", "no_year"]].copy())
        for s in SEEDS:
            if f"LDA_K{KA}_s{s}" in done:
                continue
            r = run_lda(LDA_DICT, LDA_CORPUS, KA, s)
            ev = eval_topics(r["words"], LDA_TOK, LDA_DICT, full=True)
            ev["sil_sbert"] = silhouette(EMB, r["topics"][COMMON], "cosine")
            ev.update({"key": f"LDA_K{KA}_s{s}", "model": "LDA", "seed": s, "n_topics": KA, "K": KA,
                       "perplexity_in": perplexity(r["model"], LDA_CORPUS),
                       "perplexity_heldout": heldout_perplexity(LDA_TOK, KA, s),
                       "fit_s": r["fit_s"], "n_empty_bow": r["n_empty_bow"],
                       "doc_counts": Counter(r["topics"].tolist()),
                       "n_unassigned": int((r["topics"] == -1).sum()),
                       "min_dominant_prob": float(np.nanmin(r["prob"]))})
            save_rec(name, ev)
            save_topics(f"main_K{KA}", f"s{s}", "LDA", r["words"])
            assign_alt[f"lda_s{s}"] = r["topics"]
            assign_alt[f"lda_prob_s{s}"] = np.round(r["prob"], 4)
            save_csv_atomic(assign_alt, ap_alt)
            log(f"  LDA K={KA} s{s}: Cv={ev['cv_V6_final']:.4f} NPMI={ev['npmi_final']:.4f} TD={ev['td_final']:.3f}")
    except Exception:
        log_error("ldaalt")

# ── 5.6 ablation ──────────────────────────────────────────────────────
if want("ablation"):
    try:
        done = done_keys("ablation")
        # varian non-embedding dulu; varian embedding paling akhir (butuh model tambahan)
        variants = [("dimred", "pca"), ("cluster", "kmeans"), ("input", "title_only"),
                    ("ctfidf", "bm25_off"), ("vectorizer", "unigram")] + \
                   [("emb", e) for e in EMB_ABLATION]
        # teks title-only
        t_bt = df["title_en"].apply(preprocess_for_bertopic)
        t_mask = t_bt.str.strip().str.len() > 5
        t_docs = t_bt[t_mask].tolist()
        t_lda = [[w for w in preprocess_for_lda(x).split() if w not in ALL_STOPWORDS] for x in df["title_en"]]
        for kind, val in variants:
          try:
            for s in SEEDS:
                key = f"{kind}:{val}_s{s}"
                if key in done:
                    continue
                if kind == "emb":
                    e, enc = embed(val, BERT_DOCS)
                    b = run_bertopic(BERT_DOCS, e, s, MCS_RULE)
                elif kind == "dimred":
                    b = run_bertopic(BERT_DOCS, EMB, s, MCS_RULE, dimred="pca")
                elif kind == "cluster":
                    b = run_bertopic(BERT_DOCS, EMB, s, MCS_RULE, cluster="kmeans", kmeans_k=K_BERT)
                elif kind == "ctfidf":
                    b = run_bertopic(BERT_DOCS, EMB, s, MCS_RULE, bm25=False)
                elif kind == "vectorizer":
                    b = run_bertopic(BERT_DOCS, EMB, s, MCS_RULE, ngram=(1, 1))
                else:
                    e, enc = embed(EMB_PRIMARY, t_docs)
                    b = run_bertopic(t_docs, e, s, MCS_RULE)
                ev = eval_topics(b["words"], full=False)
                ev.update({"key": key, "model": "BERTopic", "variant": f"{kind}:{val}", "seed": s,
                           "n_topics": b["n_topics"],
                           "outliers_before_pct": 100 * b["outliers_before"] / max(1, len(b["topics"])),
                           "sil_umap": silhouette(b["reduced"], b["topics"]), "fit_s": b["fit_s"],
                           "n_clusters_raw": b["n_clusters_raw"],
                           "min_df_fallback_fit": b["min_df_fallback_fit"]})
                save_rec("ablation", ev)
                save_topics("ablation", key, "BERTopic", b["words"])
                if kind == "input":
                    d2, c2 = lda_corpus(t_lda)
                    r = run_lda(d2, c2, K_STAR, s)
                    ev = eval_topics(r["words"], full=False)
                    ev.update({"key": f"LDA_{key}", "model": "LDA", "variant": "input:title_only",
                               "seed": s, "n_topics": K_STAR})
                    save_rec("ablation", ev)
                    save_topics("ablation", f"LDA_{key}", "LDA", r["words"])
            log(f"  ablation {kind}:{val} selesai")
          except Exception:
            log_error(f"ablation {kind}:{val}")
    except Exception:
        log_error("ablation")

# ── 5.7 scalability ───────────────────────────────────────────────────
if want("scal"):
    try:
        from hdbscan import HDBSCAN
        from umap import UMAP
        done = done_keys("scal")
        fracs = [0.5, 1.0] if QUICK else [0.25, 0.5, 0.75, 1.0]
        for fr in fracs:
            for s in SEEDS[:3]:
                key = f"f{fr}_s{s}"
                if key in done:
                    continue
                rng = np.random.default_rng(s)
                n = int(round(fr * len(BERT_DOCS)))
                idx = np.sort(rng.choice(len(BERT_DOCS), n, replace=False))
                sub_docs = [BERT_DOCS[i] for i in idx]
                sub_tok = [LDA_TOK[BERT_IDX[i]] for i in idx]
                t0 = time.perf_counter()
                d, c = lda_corpus(sub_tok)
                LdaModel(corpus=c, id2word=d, num_topics=K_STAR, random_state=s, passes=20,
                         iterations=50, alpha="auto", eta="auto", eval_every=None)
                lda_s = time.perf_counter() - t0
                if args.dry_run:
                    e = EMB[idx]
                    enc = float("nan")
                else:
                    st = load_st(EMB_PRIMARY)
                    t0 = time.perf_counter()
                    e = st.encode(sub_docs, batch_size=64, show_progress_bar=False)
                    enc = time.perf_counter() - t0
                t0 = time.perf_counter()
                red = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine",
                           random_state=s).fit_transform(e)
                umap_s = time.perf_counter() - t0
                t0 = time.perf_counter()
                HDBSCAN(min_cluster_size=max(3, n // 30), min_samples=3).fit(red)
                hdb_s = time.perf_counter() - t0
                b = run_bertopic(sub_docs, e, s, max(3, n // 30))
                rss = None
                try:
                    import psutil
                    rss = psutil.Process().memory_info().rss / 1e6
                except Exception:
                    pass
                save_rec("scal", {"key": key, "fraction": fr, "seed": s, "n_docs": n,
                                  "lda_fit_s": lda_s, "bert_encode_s": enc, "bert_umap_s": umap_s,
                                  "bert_hdbscan_s": hdb_s, "bert_pipeline_fit_s": b["fit_s"],
                                  "rss_mb": rss})
            log(f"  scal {fr} selesai")
    except Exception:
        log_error("scal")

# ── 5.8 human evaluation form ─────────────────────────────────────────
if want("humaneval"):
    try:
        ap_ = os.path.join(OUT, "assignments_main.csv")
        tops = {r["model"]: r["words"] for r in load_recs("topics")
                if r["exp"] == "main" and r["run"] == f"s{REF_SEED}"}
        if os.path.exists(ap_) and len(tops) == 2:
            A = pd.read_csv(ap_)
            rows = []
            for k, words in enumerate(tops["LDA"]):
                sub = A[A[f"lda_s{REF_SEED}"] == k].sort_values(f"lda_prob_s{REF_SEED}", ascending=False)
                rows.append(("LDA", k + 1, words, df.loc[sub["doc_id"].head(5), "title"].tolist()))
            bcol = A[f"bert_s{REF_SEED}"].to_numpy()
            for k, words in enumerate(tops["BERTopic"]):
                ids = np.where(bcol == k)[0]
                if len(ids) == 0:
                    rows.append(("BERTopic", k + 1, words, []))
                    continue
                pos = np.searchsorted(BERT_IDX, ids)
                cen = EMB[pos].mean(0)
                sim = (EMB[pos] @ cen) / (np.linalg.norm(EMB[pos], axis=1) * np.linalg.norm(cen) + 1e-12)
                best = ids[np.argsort(-sim)[:5]]
                rows.append(("BERTopic", k + 1, words, df.loc[best, "title"].tolist()))
            rng = np.random.default_rng(2026)
            order = rng.permutation(len(rows))
            set_map = {"LDA": "A", "BERTopic": "B"} if rng.random() < 0.5 else {"LDA": "B", "BERTopic": "A"}
            form, key = [], []
            for j, i in enumerate(order, 1):
                m, k, words, titles = rows[i]
                code = f"T{j:02d}"
                form.append({"Topic_Code": code, "Top_10_Keywords": ", ".join(words),
                             "Example_Titles": "\n".join(f"- {t}" for t in titles),
                             "Interpretability (1-5)": "", "Usefulness_for_Research_Planning (1-5)": "",
                             "Suggested_Label": "", "Comments": ""})
                key.append({"Topic_Code": code, "Set": set_map[m], "Model": m, "Topic_ID": k})
            F = pd.DataFrame(form)
            F.to_csv(os.path.join(OUT, "human_eval_form.csv"), index=False, encoding="utf-8-sig")
            pd.DataFrame(key).to_csv(os.path.join(OUT, "human_eval_KEY_jangan_dibagikan.csv"), index=False)
            petunjuk = pd.DataFrame({"Petunjuk / Instructions": [
                "Setiap baris adalah satu topik hasil pemodelan topik otomatis atas publikasi dosen Prodi Sistem Informasi.",
                "Baca 10 kata kunci dan contoh judul, lalu beri nilai 1-5 pada dua kolom penilaian.",
                "Interpretability: 1 = kata kunci tidak membentuk tema yang jelas; 5 = tema sangat jelas dan mudah diberi nama.",
                "Usefulness: 1 = tidak berguna untuk perencanaan riset prodi; 5 = sangat berguna (mis. untuk kelompok riset/roadmap).",
                "Isi Suggested_Label dengan nama topik menurut Anda (opsional). Nilai secara independen, jangan berdiskusi dengan penilai lain.",
                "Each row is one automatically generated topic. Rate Interpretability and Usefulness on a 1-5 scale."]})
            try:
                with pd.ExcelWriter(os.path.join(OUT, "human_eval_form.xlsx")) as w:
                    petunjuk.to_excel(w, sheet_name="Petunjuk", index=False)
                    F.to_excel(w, sheet_name="Penilaian", index=False)
            except Exception:
                log("  (openpyxl tidak ada — formulir hanya CSV)")
            log(f"humaneval: formulir {len(F)} topik dibuat (Set A/B anonim)")
        else:
            log("humaneval dilewati: run main seed acuan belum ada")
    except Exception:
        log_error("humaneval")

# ════════════════════════════════════════════════════════════════════
# 6. RINGKASAN CEPAT (angka final dihitung ulang setelah diunggah)
# ════════════════════════════════════════════════════════════════════
try:
    lines = [f"# Ringkasan cepat Tahap 2 ({'DRY-RUN — JANGAN DIPAKAI' if args.dry_run else 'quick' if QUICK else 'full'})",
             f"- Dokumen: {N_DOCS} | seeds: {len(SEEDS)} | K* LDA = {K_STAR} | modal K BERTopic = {K_BERT} | min_cluster_size = {MCS_RULE}",
             "", "| Metrik | LDA (mean ± SD) | BERTopic (mean ± SD) |", "|---|---|---|"]
    M = pd.DataFrame(load_recs("main"))
    if len(M):
        for col in ["n_topics", "cv_V6_final", "npmi_final", "td_final", "td_raw", "cv_V4_ver3",
                    "cv_V0_native", "sil_sbert", "fit_s"]:
            cells = []
            for mdl in ["LDA", "BERTopic"]:
                mu, sd, n = mean_sd(M.loc[M.model == mdl, col].tolist() if col in M else [])
                cells.append(f"{mu:.4f} ± {sd:.4f} (n={n})" if n else "—")
            lines.append(f"| {col} | {cells[0]} | {cells[1]} |")
        try:
            from scipy.stats import wilcoxon
            a = M[M.model == "LDA"].set_index("seed")["cv_V6_final"]
            b = M[M.model == "BERTopic"].set_index("seed")["cv_V6_final"]
            j = a.index.intersection(b.index)
            if len(j) >= 2:
                lines.append(f"\nWilcoxon Cv (paired by seed, n={len(j)}): p = {wilcoxon(a[j], b[j]).pvalue:.4g}")
        except Exception:
            pass
    lines.append(f"\nTotal waktu: {(time.time() - T_START) / 60:.1f} menit")
    open(os.path.join(OUT, "RINGKASAN_CEPAT.md"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))
except Exception:
    log_error("ringkasan")

log(f"=== SELESAI dalam {(time.time() - T_START) / 60:.1f} menit. Zip folder '{OUT}' lalu unggah ke Claude.")
