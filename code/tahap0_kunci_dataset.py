"""
TAHAP 0 — KUNCI DATASET (revisi IJISA PAPER023853-1)

Input : data_preprocessed.csv  (1.142 dok, output preprocessing.py lama)
Output: data/data_final.csv          -> dataset terkunci untuk semua eksperimen
        data/dedup_removed.csv        -> daftar dokumen yang dibuang + alasannya
        data/tahap0_summary.json      -> angka untuk Table 1 / Table 2 naskah

Keputusan (disetujui penulis, 27-11-2026):
  1. Deduplikasi ulang memakai judul ternormalisasi (lowercase, spasi dirapikan).
     Menangkap 13 duplikat yang lolos dari dedup exact-match sebelumnya
     (paper co-authored yang muncul di profil Scholar beberapa dosen).
     Bila salah satu salinan punya abstrak, salinan itu yang dipertahankan.
  2. Dokumen tanpa tahun (year kosong) TETAP dipakai untuk topic modeling,
     tetapi DIKELUARKAN dari analisis temporal & lifecycle.
  3. Analisis temporal & lifecycle hanya memakai tahun penuh 2010–2025.
     Tahun 2026 = tahun parsial (data diambil Juli 2026), dilaporkan terpisah.

Preprocessing teks TIDAK diulang: preprocessing bersifat per-dokumen, jadi
kolom title_clean_lda / title_clean_bertopic untuk 1.129 dokumen identik
dengan hasil run sebelumnya.
"""
import json, os, sys
import pandas as pd

SRC_RAW = sys.argv[1] if len(sys.argv) > 1 else "semua_artikel.csv"
SRC_PRE = sys.argv[2] if len(sys.argv) > 2 else "data_preprocessed.csv"
OUT_DIR = sys.argv[3] if len(sys.argv) > 3 else "data"
os.makedirs(OUT_DIR, exist_ok=True)

FULL_YEAR_MIN, FULL_YEAR_MAX, PARTIAL_YEAR = 2010, 2025, 2026


def norm_title(s: pd.Series) -> pd.Series:
    return (s.astype(str).str.lower().str.strip()
             .str.replace(r"\s+", " ", regex=True))


raw = pd.read_csv(SRC_RAW, encoding="utf-8")
pre = pd.read_csv(SRC_PRE, encoding="utf-8")
pre["year"] = pd.to_numeric(pre["year"], errors="coerce")

# ── Rekonstruksi alur seleksi lama (untuk dilaporkan di naskah) ─────────
raw_y = pd.to_numeric(raw["year"], errors="coerce")
n_raw = len(raw)
exact = raw.drop_duplicates(subset=["title"], keep="first")
n_exact_dup = n_raw - len(exact)

# ── Dedup ternormalisasi pada dataset 1.142 ────────────────────────────
pre = pre.reset_index(drop=True)
pre["_orig_idx"] = pre.index
pre["_key"] = norm_title(pre["title"])
pre["_has_abs"] = pre["has_abstract"].fillna(False).astype(bool)
# urutan prioritas: punya abstrak dulu, lalu urutan asli
order = pre.sort_values(["_key", "_has_abs", "_orig_idx"],
                        ascending=[True, False, True])
keep_idx = order.drop_duplicates(subset=["_key"], keep="first")["_orig_idx"]
removed = pre[~pre["_orig_idx"].isin(keep_idx)].copy()
final = pre[pre["_orig_idx"].isin(keep_idx)].sort_values("_orig_idx").copy()

kept_by_key = final.set_index("_key")
removed["kept_title"] = removed["_key"].map(kept_by_key["title"])
removed["kept_author"] = removed["_key"].map(kept_by_key["author_name"])
removed["reason"] = "case-insensitive duplicate title (co-authored paper listed in multiple profiles)"

# ── Buang entri non-publikasi (keputusan D12, 27-11-2026) ───────────────
# Diidentifikasi dengan meninjau manual SEMUA judul <= 4 kata (48 judul) dan
# judul yang cocok pola dokumen administratif. Hanya kasus yang jelas dibuang;
# judul buku asli yang pendek (mis. "Audit sistem informasi") dipertahankan,
# dan kasus ambigu ("CCER", 3 penulis) juga dipertahankan.
NONPUB = {
    # C1 dokumen administratif / front matter, bukan publikasi ilmiah
    "List of DIKTI-PBPLN Scholarship Applicants": "C1 administrative list",
    "LEMBAR PERNYATAAN": "C1 statement sheet (thesis front matter)",
    "Steering Committee Co-Chairs": "C1 proceedings front matter",
    "Honorary Chairs": "C1 proceedings front matter",
    "Pendahuluan": "C1 thesis chapter ('Bab I Pendahuluan')",
    # C2 potongan hasil parsing sitasi Google Scholar (nama/kota/tahun, bukan judul)
    "& Wiyono, AS (2021)": "C2 citation-parsing fragment",
    "Yuniansyah, & Rivanthio": "C2 citation-parsing fragment",
    "Bandung: Pt": "C2 citation-parsing fragment",
    "Kom.(2013)": "C2 citation-parsing fragment",
    "Mochammad. 2014": "C2 citation-parsing fragment",
    "Generated VB. 6": "C2 citation-parsing fragment of a book record",
    "Analisis dan Perancangan": "C2 truncated variant of the UML book record",
    "Artificial Intellegence. Jakarta Barat": "C2 citation-parsing variant of the AI book record",
    # C3 duplikat buku (penulis, penerbit & tahun sama; beda ejaan/bahasa judul)
    "Analisa dan Perancangan UML": "C3 near-duplicate of 'Analisis dan Perancangan UML' (Graha Ilmu, 2013)",
    "Artificial Intellegence": "C3 near-duplicate of 'Kecerdasan Buatan' (V Amrizal & Q Aini, Halaman Moeka, 2013)",
}
NONPUB_PREFIX = {"PROGRAM STUDI SISTEM INFORMASI FAKULTAS SAINS DAN TEKNOLOGI": "C1 thesis cover page",
                 "Karjono and YHK Lubis": "C2 citation-parsing fragment",
                 "Zulfiandri, and AMA Syafi": "C2 citation-parsing fragment"}
reason = final["title"].map(NONPUB)
for pre, why in NONPUB_PREFIX.items():
    reason = reason.where(~(reason.isna() & final["title"].astype(str).str.startswith(pre)), why)
nonpub = final[reason.notna()].copy()
nonpub["reason"] = reason[reason.notna()]
final = final[reason.isna()].copy()
nonpub[["title", "author_name", "year", "reason"]].to_csv(f"{OUT_DIR}/nonpublication_removed.csv", index=False, encoding="utf-8")
print(f"[non-publication] dibuang: {len(nonpub)}")

# ── Flag tahun ──────────────────────────────────────────────────────────
final["no_year"] = final["year"].isna()
final["in_temporal"] = final["year"].between(FULL_YEAR_MIN, FULL_YEAR_MAX)
final["partial_year"] = final["year"] == PARTIAL_YEAR

# Teks mentah (EN) dari semua_artikel.csv, dipetakan lewat judul exact.
# Dipakai di Tahap 2 untuk (a) cek reproduksi preprocessing dan
# (b) ablation input title-only vs title+abstract.
raw_text = raw.drop_duplicates(subset=["title"], keep="first").set_index("title")
final["title_en"] = final["title"].map(raw_text["title_en"])
final["combined_text_en"] = final["title"].map(raw_text["combined_text_en"])
assert final["title_en"].notna().all() and final["combined_text_en"].notna().all(), "ada judul yang tidak terpetakan ke semua_artikel.csv"

cols = ["author_id", "author_name", "title", "title_clean_lda",
        "title_clean_bertopic", "year", "cited_by", "token_count_lda",
        "has_abstract", "no_year", "in_temporal", "partial_year",
        "title_en", "combined_text_en"]
final[cols].to_csv(f"{OUT_DIR}/data_final.csv", index=False, encoding="utf-8")
removed[["title", "author_name", "year", "kept_title", "kept_author",
         "reason"]].to_csv(f"{OUT_DIR}/dedup_removed.csv", index=False,
                           encoding="utf-8")

tok = final["token_count_lda"]
summary = {
    "selection_flow": {
        "initial_records": n_raw,
        "exact_duplicate_titles_removed": n_exact_dup,
        "case_insensitive_duplicates_removed": int(len(removed)),
        "total_duplicates_removed": int(n_exact_dup + len(removed)),
        "pre_2010_removed": int((pd.to_numeric(exact["year"], errors="coerce") < 2010).sum()),
        "non_publication_records_removed": int(len(nonpub)),
        "final_documents": int(len(final)),
    },
    "year_coverage": {
        "documents_with_year_2010_2025 (temporal analysis)": int(final["in_temporal"].sum()),
        "documents_2026_partial_year": int(final["partial_year"].sum()),
        "documents_without_year (modeling only)": int(final["no_year"].sum()),
    },
    "text": {
        "documents_with_abstract": int(final["_has_abs"].sum()),
        "pct_with_abstract": round(final["_has_abs"].mean() * 100, 2),
        "lda_tokens_mean": round(tok.mean(), 2),
        "lda_tokens_median": float(tok.median()),
        "lda_tokens_std": round(tok.std(), 2),
        "lda_tokens_min": int(tok.min()),
        "lda_tokens_q1": float(tok.quantile(.25)),
        "lda_tokens_q3": float(tok.quantile(.75)),
        "lda_tokens_max": int(tok.max()),
        "lda_tokens_mean_title_only": round(tok[~final["_has_abs"]].mean(), 2),
        "lda_tokens_mean_with_abstract": round(tok[final["_has_abs"]].mean(), 2),
        "lda_vocabulary_size_before_filter": int(len(set(" ".join(final["title_clean_lda"].astype(str)).split()))),
    },
    "docs_per_year": {str(int(k)): int(v) for k, v in final["year"].value_counts().sort_index().items()},
}
with open(f"{OUT_DIR}/tahap0_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print(json.dumps(summary, indent=2, ensure_ascii=False))
