# Hasil Analisis Tahap 2

Seeds: [42, 101, 202, 303, 404, 505, 606, 707, 808, 909] | K* LDA = 3 | top-N = 10 | min_cluster_size = 36

## A. Hardware & software

- CPU: Intel(R) Xeon(R) Processor @ 2.10GHz (2 cores), RAM 8.41 GB, GPU: none
- Python 3.13.18 | numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, sklearn 1.9.1, gensim 4.4.0, bertopic 0.17.4, umap 0.6.0, hdbscan n/a, sentence_transformers 6.3.0, nltk 3.10.4, transformers 5.24.1


## A2. Konfigurasi (untuk tabel hyperparameter)

```json
{
  "lda": {
    "library": "gensim.models.LdaModel",
    "inference": "online variational Bayes (Hoffman et al., 2010)",
    "alpha": "auto (asymmetric, learned from data)",
    "eta": "auto (learned from data)",
    "passes": 20,
    "iterations": 50,
    "chunksize": 2000,
    "update_every": 1,
    "dictionary_filter": {
      "no_below": 3,
      "no_above": 0.5
    },
    "k_search_range": [
      2,
      15
    ],
    "k_selection_rule": "K with the highest mean Cv (shared reference, V6) across 10 seeds among K=3..15; K=2 excluded a priori because a binary split cannot represent a research portfolio (rule fixed before the final run; the global maximum is also reported)"
  },
  "bertopic": {
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2 (384-d)",
    "umap": {
      "n_neighbors": 15,
      "n_components": 5,
      "min_dist": 0.0,
      "metric": "cosine"
    },
    "hdbscan": {
      "min_cluster_size": "floor(n_docs/30)",
      "min_samples": 3,
      "metric": "euclidean",
      "cluster_selection_method": "eom",
      "min_cluster_size_value": 36
    },
    "vectorizer": {
      "type": "CountVectorizer",
      "ngram_range": [
        1,
        2
      ],
      "min_df": 2,
      "stop_words": "NLTK English + sklearn English + generic academic list"
    },
    "ctfidf": {
      "bm25_weighting": true,
      "reduce_frequent_words": true
    },
    "outlier_reduction": "reduce_outliers(strategy='c-tf-idf') then update_topics()"
  },
  "evaluation": {
    "coherence_final": "C_v, gensim CoherenceModel, shared reference corpus (title_clean_bertopic -> lowercase, digits/punctuation removed, WordNet-lemmatized); topic words lemmatized, multi-word phrases split into unigrams, first 10 unique unigrams per topic (V6)",
    "npmi": "C_NPMI, same setup as V6",
    "diversity_final": "unique unigrams / (K x 10) on the V6 word lists",
    "silhouette": "BERTopic: UMAP space (euclidean); both models: SBERT space (cosine) on the common document set",
    "perplexity": "LDA only; 2^(-per-word bound), in-sample and held-out (80/20 split)"
  },
  "data": {
    "file": "data_final.csv",
    "n_docs": 1110,
    "n_docs_bertopic": 1109,
    "n_docs_dropped_bertopic_len_le_5": 1
  }
}
```


## A3. Cek reproduksi preprocessing

```json
{
  "lda_match_rate": 1.0,
  "bertopic_match_rate": 1.0,
  "n": 1110
}
```


## B. LDA: pencarian K (mean ± SD antar seed)

| K | Cv (shared ref.) | Cv (native) | NPMI | TD | Perplexity | p vs best-mean K (Wilcoxon) |
|---|---|---|---|---|---|---|
| 2 | 0.3860 ± 0.0530 | 0.4318 ± 0.0475 | 0.0244 | 0.84 | 70.0 ± 1.2 | 0.9219 |
| 3 | 0.3946 ± 0.0376 | 0.4378 ± 0.0386 | 0.031 | 0.77 | 68.7 ± 1.1 | 1.0000 |
| 4 | 0.3906 ± 0.0372 | 0.4331 ± 0.0319 | 0.0236 | 0.7 | 69.4 ± 1.0 | 0.3750 |
| 5 | 0.3780 ± 0.0250 | 0.4273 ± 0.0348 | 0.0289 | 0.674 | 70.9 ± 1.2 | 0.1934 |
| 6 | 0.3898 ± 0.0244 | 0.4348 ± 0.0378 | 0.0142 | 0.662 | 71.4 ± 1.1 | 0.4316 |
| 7 | 0.3799 ± 0.0232 | 0.4248 ± 0.0329 | 0.0171 | 0.637 | 72.5 ± 1.4 | 0.2754 |
| 8 | 0.3803 ± 0.0377 | 0.4302 ± 0.0420 | 0.0087 | 0.629 | 72.9 ± 1.5 | 0.3223 |
| 9 | 0.3620 ± 0.0217 | 0.4056 ± 0.0257 | -0.0061 | 0.636 | 73.7 ± 1.9 | 0.0195 |
| 10 | 0.3725 ± 0.0415 | 0.4128 ± 0.0438 | -0.0102 | 0.642 | 73.8 ± 1.3 | 0.1602 |
| 11 | 0.3748 ± 0.0190 | 0.4233 ± 0.0199 | -0.011 | 0.613 | 73.9 ± 1.0 | 0.2754 |
| 12 | 0.3678 ± 0.0316 | 0.4068 ± 0.0358 | -0.0258 | 0.636 | 74.7 ± 1.7 | 0.0195 |
| 13 | 0.3733 ± 0.0182 | 0.4173 ± 0.0210 | -0.0323 | 0.624 | 74.5 ± 1.1 | 0.1055 |
| 14 | 0.3783 ± 0.0384 | 0.4205 ± 0.0414 | -0.0253 | 0.615 | 74.6 ± 1.0 | 0.3750 |
| 15 | 0.3755 ± 0.0209 | 0.4135 ± 0.0287 | -0.026 | 0.615 | 75.0 ± 0.6 | 0.3750 |

Friedman test (Cv antar K): p = 0.2834.

K dengan rata-rata Cv tertinggi = 3; K* terpilih = **3**. Alasan: K with the highest mean Cv (shared reference, V6) across 10 seeds among K=3..15; K=2 excluded a priori because a binary split cannot represent a research portfolio (rule fixed before the final run; the global maximum is also reported)


## C. Perbandingan utama (mean ± SD)

| Metric | LDA (K=3, main) | LDA (K=4, alternative) | BERTopic |
|---|---|---|---|
| Number of topics | 3.00 ± 0.00 | 4.00 ± 0.00 | 11.50 ± 1.72 |
| Topic coherence Cv | 0.3946 ± 0.0376 | 0.3906 ± 0.0372 | 0.4743 ± 0.0228 |
| NPMI | 0.0310 ± 0.0169 | 0.0236 ± 0.0167 | -0.0233 ± 0.0346 |
| Topic diversity (10 unigrams) | 0.7700 ± 0.0656 | 0.7000 ± 0.0624 | 0.9439 ± 0.0195 |
| Topic diversity (raw terms) | 0.7700 ± 0.0656 | 0.7000 ± 0.0624 | 0.9880 ± 0.0050 |
| Silhouette, SBERT space (cosine) | 0.0304 ± 0.0092 | 0.0177 ± 0.0098 | 0.0536 ± 0.0061 |
| Silhouette, UMAP space | — | — | 0.3567 ± 0.0270 |
| Perplexity, in-sample | 68.7 ± 1.1 | 69.4 ± 1.0 | — |
| Perplexity, held-out 20% | 109.1 ± 4.0 | 131.2 ± 6.5 | — |
| Outliers before reduction (%) | — | — | 12.60 ± 3.21 |
| Unassigned documents | 6.0 ± 0.0 | 6.0 ± 0.0 | — |
| Fit time (s) | 2.59 ± 0.14 | 2.59 ± 0.20 | 2.94 ± 3.04 |
| Embedding time (s) | — | — | 6.77 ± 0.00 |


## C2. Uji statistik (berpasangan per seed + independen; koreksi Holm untuk 3 metrik)

| Comparison | Metric | n | Mean diff (BERTopic−LDA) | Wilcoxon W | p (Wilcoxon) | rank-biserial r | U | p (Mann–Whitney U) | Cliff's δ | |δ| magnitude | BERTopic > LDA in | p Holm (Wilcoxon) | p Holm (Mann–Whitney U) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BERTopic vs LDA K=3 (main) | Cv | 10 | 0.0797 | 0.0 | 0.001953 | 1.0 | 98.0 | 0.0003298 | 0.96 | large | 10/10 seeds | 0.005859 | 0.0006597 |
| BERTopic vs LDA K=3 (main) | NPMI | 10 | -0.0544 | 0.0 | 0.001953 | -1.0 | 5.0 | 0.0007685 | -0.9 | large | 0/10 seeds | 0.005859 | 0.0007685 |
| BERTopic vs LDA K=3 (main) | Topic diversity | 10 | 0.1739 | 0.0 | 0.001953 | 1.0 | 100.0 | 0.0001736 | 1.0 | large | 10/10 seeds | 0.005859 | 0.0005209 |
| BERTopic vs LDA K=4 (alternative) | Cv | 10 | 0.0837 | 0.0 | 0.001953 | 1.0 | 99.0 | 0.0002461 | 0.98 | large | 10/10 seeds | 0.005859 | 0.0005298 |
| BERTopic vs LDA K=4 (alternative) | NPMI | 10 | -0.0469 | 0.0 | 0.001953 | -1.0 | 3.0 | 0.0004396 | -0.94 | large | 0/10 seeds | 0.005859 | 0.0005298 |
| BERTopic vs LDA K=4 (alternative) | Topic diversity | 10 | 0.2439 | 0.0 | 0.001953 | 1.0 | 100.0 | 0.0001766 | 1.0 | large | 10/10 seeds | 0.005859 | 0.0005298 |

Catatan: dengan n pasangan, p Wilcoxon dua sisi terkecil yang mungkin = 0.001953. Wilcoxon memasangkan seed bernomor sama (pemasangan ini arbitrer antar-model), sehingga uji independen Mann–Whitney U + Cliff's δ dilaporkan juga. Holm dikoreksi per perbandingan (3 metrik). Ambang |δ|: <0,147 negligible, <0,33 small, <0,474 medium, selainnya large (Romano dkk., 2006).


## C3. Cv sebelum/sesudah setiap koreksi (Major 1e)

| Variant | LDA Cv | LDA word coverage | BERTopic Cv | BERTopic word coverage |
|---|---|---|---|---|
| V0 Native corpus (each model's own tokens) | 0.4378 ± 0.0386 | 1.000 ± 0.000 | 0.5092 ± 0.0226 | 0.972 ± 0.007 |
| V1 Shared reference, no correction | 0.3494 ± 0.0361 | 1.000 ± 0.000 | 0.4746 ± 0.0229 | 0.784 ± 0.032 |
| V2 + lemmatization alignment only | 0.3512 ± 0.0340 | 1.000 ± 0.000 | 0.4744 ± 0.0234 | 0.784 ± 0.032 |
| V3 + phrase splitting only | 0.3494 ± 0.0361 | 1.000 ± 0.000 | 0.4742 ± 0.0212 | 0.969 ± 0.009 |
| V4 + both corrections (ver3.0 manuscript) | 0.3512 ± 0.0340 | 1.000 ± 0.000 | 0.4742 ± 0.0217 | 0.969 ± 0.009 |
| V5 + reference tokenization cleaned | 0.3946 ± 0.0376 | 1.000 ± 0.000 | 0.4741 ± 0.0244 | 0.969 ± 0.009 |
| V6 + equal N = 10 unigrams (final) | 0.3946 ± 0.0376 | 1.000 ± 0.000 | 0.4743 ± 0.0228 | 0.968 ± 0.009 |

*word coverage* = proporsi kata topik yang ditemukan di kamus korpus referensi (kata yang tidak ditemukan terbuang dari perhitungan Cv).


## C4. Efek reduce_outliers (BERTopic)

| Setting | Cv | TD | NPMI | Outliers (%) | Silhouette (UMAP) |
|---|---|---|---|---|---|
| Without reduce_outliers | 0.4671 ± 0.0241 | 0.9343 ± 0.0183 | 0.0032 ± 0.0320 | 12.60 ± 3.21 | 0.5083 ± 0.0323 |
| With reduce_outliers (c-TF-IDF) | 0.4743 ± 0.0228 | 0.9439 ± 0.0195 | -0.0233 ± 0.0346 | 0.15 ± 0.04 | 0.3567 ± 0.0270 |


## D. Perbandingan pada jumlah topik setara

| Configuration | Topics | Cv | NPMI | TD | Silhouette SBERT |
|---|---|---|---|---|---|
| LDA K=3 (main) | 3.0 ± 0.0 | 0.3946 ± 0.0376 | 0.0310 ± 0.0169 | 0.7700 ± 0.0656 | 0.0304 ± 0.0092 |
| BERTopic (main) | 11.5 ± 1.7 | 0.4743 ± 0.0228 | -0.0233 ± 0.0346 | 0.9439 ± 0.0195 | 0.0536 ± 0.0061 |
| BERTopic reduced to K=3 (= LDA K*) | 3.0 ± 0.0 | 0.2737 ± 0.0064 | -0.0604 ± 0.0335 | 0.9690 ± 0.0196 | 0.0824 ± 0.0020 |
| LDA K=13 (= modal BERTopic K) | 13.0 ± 0.0 | 0.3733 ± 0.0182 | -0.0323 ± 0.0174 | 0.6238 ± 0.0309 | -0.0044 ± 0.0066 |


## E. Sensitivitas min_cluster_size (HDBSCAN)

| min_cluster_size | Topics | Topics (range) | Outliers before reduction (%) | Cv | NPMI | TD | Silhouette UMAP |
|---|---|---|---|---|---|---|---|
| 20 | 18.4 ± 1.3 | 16–20 | 15.9 ± 2.1 | 0.4937 ± 0.0155 | -0.0238 ± 0.0141 | 0.9012 ± 0.0124 | 0.3381 ± 0.0221 |
| 30 | 12.3 ± 1.9 | 10–14 | 12.4 ± 3.5 | 0.4912 ± 0.0213 | -0.0053 ± 0.0184 | 0.9420 ± 0.0200 | 0.3523 ± 0.0254 |
| 36 | 11.5 ± 1.7 | 8–13 | 12.6 ± 3.2 | 0.4743 ± 0.0228 | -0.0233 ± 0.0346 | 0.9439 ± 0.0195 | 0.3567 ± 0.0270 |
| 50 | 9.2 ± 1.5 | 6–11 | 12.0 ± 4.4 | 0.4579 ± 0.0290 | -0.0492 ± 0.0303 | 0.9656 ± 0.0118 | 0.3591 ± 0.0253 |
| 80 | 4.9 ± 0.7 | 4–6 | 23.6 ± 8.4 | 0.4215 ± 0.0150 | -0.0407 ± 0.0297 | 0.9609 ± 0.0181 | 0.2211 ± 0.0582 |


## F. Ablation

| Model | Variant | Topics | Cv | NPMI | TD | Silhouette UMAP | ΔCv vs main | p (Wilcoxon, Cv) |
|---|---|---|---|---|---|---|---|---|
| BERTopic | Main (all-MiniLM-L6-v2, UMAP, HDBSCAN, title+abstract) | 11.5 ± 1.7 | 0.4743 ± 0.0228 | -0.0233 ± 0.0346 | 0.9439 ± 0.0195 | 0.3567 ± 0.0270 | — | — |
| BERTopic | Dimensionality reduction: PCA instead of UMAP | 2.0 ± 0.0 | 0.4655 ± 0.0776 | 0.0201 ± 0.0168 | 0.9778 ± 0.0287 | 0.0961 ± 0.0545 | -0.0088 | 0.7695 |
| BERTopic | Clustering: k-means instead of HDBSCAN | 13.0 ± 0.0 | 0.4700 ± 0.0168 | 0.0349 ± 0.0260 | 0.9206 ± 0.0071 | 0.5007 ± 0.0087 | -0.0043 | 0.6953 |
| BERTopic | Input: title only (no abstracts) | 12.0 ± 1.6 | 0.4092 ± 0.0281 | -0.0094 ± 0.0250 | 0.9270 ± 0.0109 | 0.3414 ± 0.0299 | -0.0651 | 0.001953 |
| LDA | Input: title only (no abstracts) | 3.0 ± 0.0 | 0.3558 ± 0.0435 | 0.0090 ± 0.0189 | 0.7467 ± 0.0526 | — | -0.0388 | 0.04883 |
| BERTopic | Embedding: all-MiniLM-L12-v2 (English, 12 layers) | 10.1 ± 2.7 | 0.4822 ± 0.0364 | -0.0244 ± 0.0411 | 0.9441 ± 0.0216 | 0.2200 ± 0.0742 | +0.0079 | 0.7695 |
| BERTopic | Embedding: paraphrase-multilingual-MiniLM-L12-v2 (50+ languages) | 5.5 ± 2.8 | 0.4485 ± 0.0651 | -0.0275 ± 0.0415 | 0.9635 ± 0.0257 | 0.2819 ± 0.0500 | -0.0258 | 0.2754 |
| BERTopic | c-TF-IDF: BM25 weighting off | 11.5 ± 1.7 | 0.4795 ± 0.0188 | -0.0170 ± 0.0323 | 0.9472 ± 0.0187 | 0.3568 ± 0.0270 | +0.0052 | 0.08398 |
| BERTopic | Vectorizer: unigrams only (no bigrams) | 11.5 ± 1.7 | 0.4234 ± 0.0143 | -0.0997 ± 0.0126 | 0.9744 ± 0.0081 | 0.3584 ± 0.0249 | -0.0509 | 0.001953 |
| LDA | Main (K=3, title+abstract) | 3.0 ± 0.0 | 0.3946 ± 0.0376 | 0.0310 ± 0.0169 | 0.7700 ± 0.0656 | — | — | — |

ΔCv dan p: dibandingkan berpasangan per seed dengan konfigurasi utama model yang sama (BERTopic utama atau LDA utama).


## G. Runtime vs ukuran korpus (rata-rata 3 seed, detik)

| n_docs | lda_fit_s | bert_encode_s | bert_umap_s | bert_hdbscan_s | bert_pipeline_fit_s |
|---|---|---|---|---|---|
| 277.0 | 0.6 | 2.95 | 0.35 | 0.0 | 0.43 |
| 554.0 | 1.19 | 3.99 | 0.83 | 0.01 | 1.0 |
| 832.0 | 1.84 | 5.29 | 1.28 | 0.01 | 1.36 |
| 1109.0 | 2.54 | 5.89 | 1.75 | 0.02 | 2.0 |


## H. Aturan lifecycle (dievaluasi berurutan, aturan pertama yang terpenuhi dipakai)

| Order | Phase | Decision rule |
|---|---|---|
| 0 | Insufficient data | documents 2010–2025 < 15 |
| 1 | Emerging | (first active year ≥ 2018 OR share 2010–2015 < 1%) AND OLS slope 2021–2025 > 0 AND share 2021–2025 ≥ 3% |
| 2 | Growth | (MK p < 0.05 AND Sen slope > 0) OR (OLS slope 2010–2025 ≥ +0.002 AND OLS slope 2021–2025 ≥ +0.002) |
| 3 | Declining | (MK p < 0.05 AND Sen slope < 0) OR (OLS slope 2010–2025 ≤ −0.002 AND OLS slope 2021–2025 ≤ −0.002) OR (share 2021–2025 < 0.5 × share 2010–2015 AND OLS slope 2021–2025 < 0) |
| 4 | Maturity | none of the above (stable or non-monotonic share) |

Semua slope dihitung pada **proporsi tahunan** (dokumen topik / dokumen tahun itu; satuan prop/thn, 0.002 prop/thn = 0.2 pp/thn). Tahun 2026 (parsial) dan dokumen tanpa tahun tidak dipakai. Aturan diadopsi dari paket Daffa (keputusan D15). Sensitivitas: (i) ambang ketat ±0.0035; (ii) hanya MK p < 0.05; (iii) hanya slope jendela 2021–2025 (±0.0035); (iv) aturan v1 perubahan relatif (τ = 0.2, W = 5). Kolom 'Agreement' = jumlah varian yang memberi fase sama dengan aturan utama.


## H2. Tren & lifecycle per topik (run acuan seed 42)

| Model | Topic | Top words | Docs 2010–2025 | Share 2010–2015 (%) | Share 2021–2025 (%) | Sen slope (pp/yr) | MK p | OLS slope 2021–2025 (pp/yr) | Phase | Agreement with alternatives |
|---|---|---|---|---|---|---|---|---|---|---|
| LDA | L1 | information, system, review, technology, literature, systematic | 226 | 15.1 | 28.4 | 1.329 | 0.0002 | 1.153 | Growth | 3/4 |
| LDA | L2 | system, information, design, development, management, web | 400 | 69.27 | 31.0 | -3.665 | 0.0 | -1.163 | Declining | 3/4 |
| LDA | L3 | user, analysis, application, model, service, satisfaction | 299 | 15.63 | 40.6 | 2.425 | 0.0002 | 0.009 | Growth | 2/4 |
| BERTopic | B1 | decision, decision support, employee, knowledge management, support, knowledge | 291 | 49.94 | 24.47 | -2.702 | 0.0003 | -5.107 | Declining | 4/4 |
| BERTopic | B2 | acceptance, user acceptance, intention, utaut, model, extended | 110 | 2.02 | 15.45 | 1.275 | 0.0 | 2.049 | Growth | 4/4 |
| BERTopic | B3 | pt, sales, supply, goods, marketing, production | 95 | 15.01 | 7.23 | -0.765 | 0.0068 | 1.188 | Declining | 2/4 |
| BERTopic | B4 | machine, classification, indonesian, algorithm, news, quran | 99 | 5.15 | 13.88 | 0.864 | 0.006 | 2.388 | Growth | 4/4 |
| BERTopic | B5 | strategic, project, planning, review, success, strategy | 83 | 6.56 | 10.49 | 0.31 | 0.2413 | 1.197 | Growth | 3/4 |
| BERTopic | B6 | spatial, distribution, modeling language, unified modeling, uml, unified | 52 | 13.07 | 1.47 | -0.698 | 0.0025 | 0.091 | Declining | 2/4 |
| BERTopic | B7 | usability, user experience, experience, interface, usability testing, testing | 55 | 1.53 | 10.65 | 0.552 | 0.0021 | 0.789 | Growth | 4/4 |
| BERTopic | B8 | sharia, halal, financial, sharia banking, islamic, banking | 51 | 1.41 | 7.07 | 0.525 | 0.0096 | -0.456 | Growth | 2/4 |
| BERTopic | B9 | satisfaction, user satisfaction, computing satisfaction, computing, eucs, satisfaction eucs | 48 | 1.04 | 5.31 | 0.439 | 0.1423 | -2.14 | Maturity | 2/4 |
| BERTopic | B10 | governance, security, ethical, information technology, ethics, information security | 42 | 4.27 | 3.98 | 0.086 | 0.6513 | 0.001 | Maturity | 4/4 |
| LDA K=4 (alternative) | A1 | information, system, technology, review, literature, systematic | 214 | 19.54 | 24.37 | 0.561 | 0.1254 | 1.593 | Growth | 3/4 |
| LDA K=4 (alternative) | A2 | system, information, design, development, management, web | 311 | 58.19 | 21.95 | -3.64 | 0.0 | -0.279 | Declining | 2/4 |
| LDA K=4 (alternative) | A3 | analysis, application, system, acceptance, user, model | 207 | 18.92 | 22.58 | 0.168 | 0.8219 | -1.223 | Maturity | 2/4 |
| LDA K=4 (alternative) | A4 | user, application, analysis, satisfaction, service, usability | 193 | 3.35 | 31.1 | 2.482 | 0.0006 | -0.091 | Growth | 2/4 |


## H2b. Sensitivitas aturan lifecycle

| Model | Topic | Phase | Alt: Tight threshold (±0.0035) | Alt: Strict (MK p<0.05 only) | Alt: Recent window only | Alt: Relative change (τ=0.2, W=5) |
|---|---|---|---|---|---|---|
| LDA | L1 | Growth | Growth | Growth | Growth | Maturity |
| LDA | L2 | Declining | Declining | Declining | Declining | Maturity |
| LDA | L3 | Growth | Growth | Growth | Maturity | Maturity |
| BERTopic | B1 | Declining | Declining | Declining | Declining | Declining |
| BERTopic | B2 | Growth | Growth | Growth | Growth | Growth |
| BERTopic | B3 | Declining | Declining | Declining | Growth | Growth |
| BERTopic | B4 | Growth | Growth | Growth | Growth | Growth |
| BERTopic | B5 | Growth | Growth | Maturity | Growth | Growth |
| BERTopic | B6 | Declining | Declining | Declining | Maturity | Growth |
| BERTopic | B7 | Growth | Growth | Growth | Growth | Growth |
| BERTopic | B8 | Growth | Growth | Growth | Declining | Declining |
| BERTopic | B9 | Maturity | Maturity | Maturity | Declining | Declining |
| BERTopic | B10 | Maturity | Maturity | Maturity | Maturity | Maturity |
| LDA K=4 (alternative) | A1 | Growth | Growth | Maturity | Growth | Growth |
| LDA K=4 (alternative) | A2 | Declining | Declining | Declining | Maturity | Maturity |
| LDA K=4 (alternative) | A3 | Maturity | Maturity | Maturity | Declining | Declining |
| LDA K=4 (alternative) | A4 | Growth | Growth | Growth | Maturity | Maturity |


## H3. Data mentah: jumlah dokumen per topik per tahun (LDA)

| Topic | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 (partial) | Total 2010–2025 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | 3 | 4 | 5 | 5 | 9 | 5 | 7 | 12 | 16 | 16 | 19 | 19 | 32 | 26 | 20 | 28 | 12 | 226 |
| L2 | 21 | 30 | 17 | 19 | 31 | 21 | 23 | 25 | 28 | 26 | 26 | 30 | 28 | 21 | 29 | 25 | 6 | 400 |
| L3 | 2 | 2 | 7 | 10 | 8 | 3 | 6 | 9 | 20 | 19 | 32 | 24 | 49 | 45 | 35 | 28 | 14 | 299 |
| All documents | 26 | 36 | 29 | 34 | 48 | 29 | 36 | 46 | 64 | 61 | 77 | 73 | 109 | 92 | 84 | 81 | 32 | 925 |


## H3. Data mentah: jumlah dokumen per topik per tahun (BERTopic)

| Topic | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 (partial) | Total 2010–2025 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | 16 | 22 | 14 | 12 | 20 | 15 | 17 | 11 | 20 | 16 | 22 | 29 | 25 | 25 | 12 | 15 | 5 | 291 |
| B2 | 0 | 0 | 0 | 2 | 3 | 0 | 3 | 4 | 7 | 11 | 12 | 8 | 15 | 15 | 14 | 16 | 4 | 110 |
| B3 | 5 | 6 | 3 | 5 | 9 | 3 | 3 | 6 | 8 | 6 | 9 | 4 | 10 | 4 | 2 | 12 | 3 | 95 |
| B4 | 0 | 1 | 4 | 3 | 1 | 1 | 5 | 3 | 7 | 7 | 6 | 6 | 13 | 11 | 19 | 12 | 3 | 99 |
| B5 | 3 | 1 | 0 | 1 | 4 | 4 | 3 | 7 | 5 | 4 | 4 | 5 | 16 | 5 | 9 | 12 | 3 | 83 |
| B6 | 2 | 3 | 4 | 9 | 4 | 4 | 4 | 8 | 3 | 2 | 2 | 0 | 3 | 2 | 1 | 1 | 1 | 52 |
| B7 | 0 | 1 | 0 | 1 | 0 | 1 | 0 | 0 | 1 | 2 | 2 | 5 | 8 | 14 | 16 | 4 | 3 | 55 |
| B8 | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 2 | 1 | 4 | 10 | 6 | 7 | 8 | 5 | 5 | 0 | 51 |
| B9 | 0 | 1 | 1 | 0 | 0 | 0 | 1 | 2 | 7 | 5 | 7 | 6 | 8 | 8 | 2 | 0 | 0 | 48 |
| B10 | 0 | 1 | 2 | 0 | 6 | 1 | 0 | 3 | 5 | 4 | 3 | 4 | 4 | 1 | 4 | 4 | 10 | 42 |
| All documents | 26 | 36 | 29 | 34 | 48 | 29 | 36 | 46 | 64 | 61 | 77 | 73 | 109 | 93 | 84 | 81 | 32 | 926 |


## H3. Data mentah: jumlah dokumen per topik per tahun (LDA K=4 (alternative))

| Topic | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 (partial) | Total 2010–2025 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 4 | 5 | 5 | 9 | 8 | 8 | 6 | 13 | 19 | 15 | 16 | 18 | 25 | 19 | 16 | 28 | 12 | 214 |
| A2 | 20 | 26 | 14 | 13 | 28 | 16 | 18 | 22 | 19 | 18 | 22 | 19 | 22 | 15 | 21 | 18 | 5 | 311 |
| A3 | 2 | 1 | 8 | 12 | 11 | 5 | 11 | 8 | 12 | 18 | 20 | 19 | 27 | 17 | 19 | 17 | 8 | 207 |
| A4 | 0 | 4 | 2 | 0 | 1 | 0 | 1 | 3 | 14 | 10 | 19 | 17 | 35 | 41 | 28 | 18 | 7 | 193 |
| All documents | 26 | 36 | 29 | 34 | 48 | 29 | 36 | 46 | 64 | 61 | 77 | 73 | 109 | 92 | 84 | 81 | 32 | 925 |


## I. Topik run acuan (seed 42) — untuk pelabelan

| Model | Topic | Docs | Label | Top-10 words |
|---|---|---|---|---|
| LDA | L1 | 253 | IS Management, Governance & Literature Reviews | information, system, review, technology, literature, systematic, implementation, data, digital, islamic |
| LDA | L2 | 508 | Information System Design & Development | system, information, design, development, management, web, application, analysis, jakarta, support |
| LDA | L3 | 343 | User-Centred Evaluation: Acceptance, Satisfaction & Sentiment | user, analysis, application, model, service, satisfaction, acceptance, quality, system, use |
| BERTopic | B1 | 365 | Organizational IS Development: Administrative, HR & Decision Support Systems | decision, decision support, employee, knowledge management, support, knowledge, management, design, jakarta, islamic |
| BERTopic | B2 | 130 | Technology Acceptance & Continuance Intention | acceptance, user acceptance, intention, utaut, model, extended, service, theory, use, influence |
| BERTopic | B3 | 124 | Inventory, Sales & Supply-Chain IS | pt, sales, supply, goods, marketing, production, relationship, customer, business, ecommerce |
| BERTopic | B4 | 108 | Sentiment Analysis, Text Mining & Machine Learning | machine, classification, indonesian, algorithm, news, quran, translation, public, mining, reviews |
| BERTopic | B5 | 90 | IS Strategic Planning & IS Success | strategic, project, planning, review, success, strategy, literature review, information systems, literature, systematic |
| BERTopic | B6 | 72 | Web-Based Spatial IS (GIS) & UML Modelling | spatial, distribution, modeling language, unified modeling, uml, unified, city, language, webbased, modeling |
| BERTopic | B7 | 58 | Usability & UI/UX Evaluation | usability, user experience, experience, interface, usability testing, testing, questionnaire, application usability, ux, website |
| BERTopic | B8 | 53 | Islamic Banking & Sharia Finance | sharia, halal, financial, sharia banking, islamic, banking, banks, covid19, indonesia, certification |
| BERTopic | B9 | 53 | End-User Computing Satisfaction (EUCS) | satisfaction, user satisfaction, computing satisfaction, computing, eucs, satisfaction eucs, enduser, enduser computing, user, 40 |
| BERTopic | B10 | 54 | IT Governance, Information Security & Ethics | governance, security, ethical, information technology, ethics, information security, vulnerabilities, professional, iso, data |


## J. Stabilitas partisi dokumen antar-10 seed (ARI / NMI berpasangan, invarian terhadap penomoran topik)

| Model | n_seeds | n_pairs | ARI mean | ARI min | ARI max | ARI 95% CI (jackknife) | ARI 95% CI (seed bootstrap) | NMI mean | NMI min | NMI max | NMI 95% CI (jackknife) | NMI 95% CI (seed bootstrap) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LDA K=3 (main) | 10 | 45 | 0.187 | 0.012 | 0.462 | [0.075, 0.299] | [0.111, 0.276] | 0.155 | 0.015 | 0.381 | [0.070, 0.239] | [0.098, 0.228] |
| LDA K=3 (main), only docs with dominant-topic prob ≥ 0.8 in both seeds | 10 | 45 | 0.282 | 0.022 | 0.655 | [0.111, 0.453] | [0.164, 0.416] | 0.232 | 0.026 | 0.556 | [0.102, 0.362] | [0.145, 0.342] |
| BERTopic (main) | 10 | 45 | 0.688 | 0.514 | 0.874 | [0.628, 0.748] | [0.642, 0.748] | 0.801 | 0.707 | 0.876 | [0.766, 0.837] | [0.772, 0.830] |
| LDA K=4 (alternative) | 10 | 45 | 0.151 | 0.039 | 0.224 | [0.109, 0.192] | [0.120, 0.183] | 0.142 | 0.055 | 0.222 | [0.111, 0.173] | [0.120, 0.169] |
| LDA K=4 (alternative), only docs with dominant-topic prob ≥ 0.8 in both seeds | 10 | 45 | 0.225 | 0.061 | 0.346 | [0.155, 0.294] | [0.175, 0.280] | 0.207 | 0.073 | 0.328 | [0.160, 0.255] | [0.173, 0.248] |

Setiap pasangan seed (45 pasangan) dihitung sekali; ketidakpastian diukur pada level seed (jackknife leave-one-seed-out, t df = 9; dan bootstrap 2.000 kali atas seed, pasangan seed identik dibuang), bukan memperlakukan 45 pasangan sebagai sampel independen (menghindari pseudoreplikasi). Dokumen dengan label < 0 (LDA tanpa token / di luar input BERTopic) dikeluarkan per pasangan. ARI dan NMI dipengaruhi jumlah klaster, jadi perbandingan langsung antar-model dengan K berbeda harus dibaca hati-hati.
