# Comparative Topic Modeling for Institutional Research Theme Mapping (LDA vs BERTopic)

Data, code and results for the manuscript

> Q. Aini, F. H. Balqis and D. A. H. Ramadhan, "Comparative Topic Modeling for Institutional Research Theme Mapping and Strategic Planning: Latent Dirichlet Allocation versus BERTopic in Higher Education," *International Journal of Intelligent Systems and Applications (IJISA)*, under review (PAPER023853).

The study maps the publication portfolio of the Department of Information Systems, Syarif Hidayatullah Jakarta Islamic State University, with LDA and BERTopic. It compares the two models over ten random seeds, examines topic trends from 2010 to 2025, classifies topic lifecycles and validates the topics with a blinded expert rating.

Every number in the revised manuscript can be traced to a file in `results/` or `expert_evaluation/results/`.

---

## Repository structure

```
.
├── code/
│   ├── scrape.py                      # step A: Google Scholar (SerpApi) + Semantic Scholar abstracts + translation
│   ├── preprocessing.py               # step B: text cleaning (English pipeline, NLTK); also imported by later steps
│   ├── fair_coherence.py              # shared-reference C_V helper (imported by step 2)
│   ├── tahap0_kunci_dataset.py        # step 0: deduplication, year filter, final dataset lock
│   ├── tahap2_eksperimen.py           # step 2: all experiments (K search, 10-seed comparison, ablation, ...)
│   ├── tahap2b_analisis.py            # step 2b: statistics, temporal analysis, lifecycle, tables and figures
│   ├── tahap3_formulir_final.py       # step 3: builds the blinded expert rating form (.xlsx)
│   ├── tahap3b_analisis_penilaian.py  # step 3b: analysis of the expert ratings
│   ├── fig1.py, fig1_detailed.py      # research framework figure (Fig. 1) and supplementary Fig. S1
│   ├── notebooks/                     # Google Colab notebook that runs step 2
│   └── legacy/                        # scripts of the first submission (kept for transparency, not used in the revision)
├── data/
│   ├── raw/          semua_artikel.csv (1,420 records as scraped), ringkasan_author.csv (21 profiles), translation_cache.json
│   ├── interim/      data_preprocessed.csv (output of preprocessing.py)
│   └── final/        data_final.csv (1,110 documents used in all models), dedup_removed.csv,
│                     nonpublication_removed.csv, tahap0_summary.json
├── results/
│   ├── experiments/  raw outputs of step 2 (*.jsonl, assignments, config_used.json, env.json, run.log)
│   ├── analysis/     tabel/ (CSV tables), gambar/ (figures, 300 dpi), HASIL_ANALISIS.md, analisis_labels.json
│   └── figures_manuscript/  Fig. 1 and supplementary Fig. S1 (PNG/PDF)
├── expert_evaluation/
│   ├── form/Formulir_Penilaian_Topik_FINAL.xlsx   # blank form exactly as sent to the experts
│   ├── ratings_anonymized.csv                     # 10 experts x 13 topics (390 ratings)
│   └── results/                                   # output of step 3b
├── requirements.txt
├── .env.example
├── CITATION.cff
└── LICENSE
```

Some file names, code comments and console messages are in Indonesian (for example *tahap* = step, *tabel* = table, *gambar* = figure, *formulir penilaian* = rating form). Column names and all results are in English.

---

## Data

| Item | Value |
|---|---|
| Source | Google Scholar profiles of 21 faculty members (via SerpApi), abstracts from the Semantic Scholar Graph API |
| Access date | 16 July 2026 |
| Records scraped | 1,420 |
| Removed | 258 duplicate titles (245 exact, 13 case-insensitive), 33 published before 2010, 19 non-publication records |
| Final corpus | 1,110 documents (927 dated 2010–2025 for the temporal analysis; 33 from the partial year 2026; 150 without a year, used for modeling only) |
| Text | Titles translated into English (`title_en`); an abstract was available for 43 documents (3.87%) |

The removed records and the reason for each removal are listed in `data/final/dedup_removed.csv` and `data/final/nonpublication_removed.csv`. The full selection flow is in `data/final/tahap0_summary.json`.

Main columns of `data/final/data_final.csv`:

| Column | Meaning |
|---|---|
| `author_id`, `author_name` | Google Scholar profile ID and name of the faculty member |
| `title`, `title_en` | original title and English translation |
| `title_clean_lda` | preprocessed text for LDA (tokenized, stopwords removed, lemmatized) |
| `title_clean_bertopic` | lightly cleaned text for BERTopic |
| `combined_text_en` | English title + abstract (when available) |
| `year`, `cited_by` | publication year and citation count at the access date |
| `token_count_lda`, `has_abstract`, `no_year`, `in_temporal`, `partial_year` | helper flags used in the analysis |

Because Google Scholar results change over time, re-running `scrape.py` will not return exactly the same records. Use the snapshot in `data/raw/` to reproduce the paper.

---

## How to reproduce

Tested with Python 3.13 on Linux (2-core CPU, 8 GB RAM, no GPU). The full step 2 takes about two hours on that machine.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run every command from the repository root.

**Step A–B (optional, already done).** Data collection and preprocessing of the first version. `scrape.py` needs a SerpApi key: copy `.env.example` to `.env` and fill it in. Never commit `.env`. Both scripts read and write in the current folder.

```bash
cd data/raw && python ../../code/scrape.py && cd ../..          # optional; results will differ from the snapshot
cd data/raw && python ../../code/preprocessing.py && mv data_preprocessed.csv ../interim/ && cd ../..
```

**Step 0. Lock the dataset** (deduplication, year filter, non-publication records):

```bash
python code/tahap0_kunci_dataset.py data/raw/semua_artikel.csv data/interim/data_preprocessed.csv data/final
```

**Step 2. Experiments.** Downloads the sentence-transformers models from Hugging Face on first use. If the run stops, run the same command again: finished runs are skipped. Use a new `--out` folder to rerun from scratch. `--quick` performs a short test run.

```bash
python code/tahap2_eksperimen.py --data data/final/data_final.csv --out results/experiments_rerun
# offline: --local-models <folder containing all-MiniLM-L6-v2/, all-MiniLM-L12-v2/, paraphrase-multilingual-MiniLM-L12-v2/>
```

**Step 2b. Statistics, temporal analysis, lifecycle, tables and figures:**

```bash
python code/tahap2b_analisis.py results/experiments data/final/data_final.csv results/analysis results/analysis/analisis_labels.json
```

`analisis_labels.json` holds the human-readable topic labels used in the paper. They were assigned after inspecting the keywords and titles of each topic, and B1 was revised after the expert rating.

**Step 3. Expert rating form** (anonymized topic codes T01–T13, random order):

```bash
python code/tahap3_formulir_final.py results/experiments
```

The form is written to `results/experiments/`. The copy that was sent to the experts is `expert_evaluation/form/Formulir_Penilaian_Topik_FINAL.xlsx`.

**Step 3b. Expert rating analysis:**

```bash
python code/tahap3b_analisis_penilaian.py \
    --ratings expert_evaluation/ratings_anonymized.csv \
    --main results/experiments/main.jsonl \
    --out expert_evaluation/results
```

Steps 0, 2b and 3b reproduce the packaged files byte for byte: step 0 reproduces `data/final/`, step 2b reproduces every CSV in `results/analysis/tabel/` from `results/experiments/`, and step 3b reproduces `expert_evaluation/results/`. Step 3 reproduces the content of the rating form.

### Main settings

The full configuration is saved in `results/experiments/config_used.json`. The library versions and hardware of the reported run are saved in `results/experiments/env.json`.

- Seeds: 42, 101, 202, 303, 404, 505, 606, 707, 808, 909. Seed 42 is the reference run shown in the topic tables.
- LDA: gensim `LdaModel`, online variational Bayes, `alpha` and `eta` learned (auto), 20 passes, 50 iterations, `no_below=3`, `no_above=0.5`. K was searched over 2–15 and selected by mean C_V over 10 seeds among K = 3–15, giving K* = 3. K = 4 is reported as an alternative.
- BERTopic 0.17.4:
  - embedding `sentence-transformers/all-MiniLM-L6-v2` (revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`);
  - UMAP (15 neighbors, 5 components, `min_dist=0`, cosine);
  - HDBSCAN (`min_cluster_size = floor(N/30) = 36`, `min_samples=3`);
  - CountVectorizer (1–2-grams, `min_df=2`);
  - c-TF-IDF with BM25 weighting.
- Ablation embeddings: `all-MiniLM-L12-v2` and `paraphrase-multilingual-MiniLM-L12-v2` (revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`).
- Coherence: C_V on a shared reference corpus and vocabulary for both models (variant V6 in `fair_coherence_variants.csv`), plus NPMI, topic diversity, perplexity and silhouette.

---

## Expert evaluation

Ten domain experts who are not authors of the study rated the 13 topics of the reference run between 27 November and 1 December 2026: 3 LDA topics and 10 BERTopic topics. All ten work in data science, data analytics, data engineering, machine learning or artificial intelligence.

- **Blinding.** Topics were shown with anonymized codes (T01–T13) in random order. Each code showed the top-10 keywords and example titles, with no model name. The key that links each code to its model and topic is `results/experiments/human_eval_KEY_jangan_dibagikan.csv` ("do not share"). It was withheld from the experts during the rating and is released here after the rating closed.
- **Criteria.** Interpretability, domain relevance and strategic usefulness, each on a 1–5 Likert scale. Experts could also suggest a label and write a comment.
- **Anonymity.** Experts are identified only as E01–E10. The IDs were assigned in random order and do not follow submission order or the order of names in the Acknowledgments. Names and contact details are not included.
- **Free text.** Suggested labels and comments are kept verbatim, mostly in Indonesian.

Columns of `ratings_anonymized.csv`:
- `rater`: expert ID;
- `code`: form code;
- `model`, `topic`: unblinded model and topic, where L1–L3 are LDA topics and B1–B10 are BERTopic topics;
- `interp`, `relev`, `useful`: the three ratings;
- `label`, `comment`: free text.

The analysis (step 3b) uses:
- topic-level means;
- an exact two-sided Mann–Whitney test, obtained by enumerating all 286 assignments of the 13 topics;
- Holm correction across the three criteria;
- Cliff's δ;
- Krippendorff's ordinal α with a bootstrap CI over topics (2,000 resamples, seed 42) and leave-one-expert-out α;
- Spearman correlation between the topic means and the per-topic C_V.

---

## License

- **Code** (`code/`): MIT License, see `LICENSE`.
- **Derived data, results and the expert ratings** (`data/final/`, `results/`, `expert_evaluation/`): CC BY 4.0.
- **Bibliographic metadata** (titles, abstracts, author names in `data/`) comes from public Google Scholar and Semantic Scholar records. It remains the property of the respective authors and publishers and is shared only to make the analysis reproducible.

## How to cite

Please cite the article above (see `CITATION.cff`). Contact: Qurrotul Aini, qurrotul.aini@uinjkt.ac.id.
