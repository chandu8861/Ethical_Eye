# v2.0 vs v3.0 Comparison (v3.0)

| Metric | v2.0 Baseline | v3.0 (computed) | Delta |
|---|---|---|---|
| Rule count | 12 | 21 | +9 |
| Repo size (excl. .git/models), MB | ~n/a | 485.86 | computed |
| Extension unpacked size, MB | ~n/a | 0.392 | computed |
| Evaluation sites (6 classes) | ~n/a | 24 | computed |
| Local-first default | cloud default | local_fast default + cloud_opt_in guard | privacy hardened |
| OpenCV visual engine | no | yes (< 100 ms CPU) | added |
| Zero-token summarizer | no | yes | added |
| 3-stage chained prompt router | no | yes | added |
| SQLite explanation cache | no | yes | added |

All v3.0 figures computed at runtime from the repository and detection pipeline.