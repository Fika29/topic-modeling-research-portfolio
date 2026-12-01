# Ringkasan cepat Tahap 2 (full)
- Dokumen: 1110 | seeds: 10 | K* LDA = 3 | modal K BERTopic = 13 | min_cluster_size = 36

| Metrik | LDA (mean ± SD) | BERTopic (mean ± SD) |
|---|---|---|
| n_topics | 3.0000 ± 0.0000 (n=10) | 11.5000 ± 1.7159 (n=10) |
| cv_V6_final | 0.3946 ± 0.0376 (n=10) | 0.4743 ± 0.0228 (n=10) |
| npmi_final | 0.0310 ± 0.0169 (n=10) | -0.0233 ± 0.0346 (n=10) |
| td_final | 0.7700 ± 0.0656 (n=10) | 0.9439 ± 0.0195 (n=10) |
| td_raw | 0.7700 ± 0.0656 (n=10) | 0.9880 ± 0.0050 (n=10) |
| cv_V4_ver3 | 0.3512 ± 0.0340 (n=10) | 0.4742 ± 0.0217 (n=10) |
| cv_V0_native | 0.4378 ± 0.0386 (n=10) | 0.5092 ± 0.0226 (n=10) |
| sil_sbert | 0.0304 ± 0.0092 (n=10) | 0.0536 ± 0.0061 (n=10) |
| fit_s | 2.5927 ± 0.1436 (n=10) | 2.9357 ± 3.0371 (n=10) |

Wilcoxon Cv (paired by seed, n=10): p = 0.001953

Total waktu: 3.1 menit