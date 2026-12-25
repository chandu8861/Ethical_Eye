# Component Ablation (v3.0)

| Component | TP | FP | FN | Precision | Recall | F1 | Mean Latency ms |
|---|---|---|---|---|---|---|---|
| Rules Only (Tier 0) | 31 | 0 | 12 | 1.0 | 0.7209 | 0.8378 | 0.87 |
| Text ML Only (Tier 1A) | 0 | 0 | 43 | 0.0 | 0.0 | 0.0 | 0.01 |
| UI Geometry Only (Tier 1B) | 0 | 0 | 43 | 0.0 | 0.0 | 0.0 | 0.01 |
| OpenCV Visual Only (Tier 2) | 0 | 0 | 43 | 0.0 | 0.0 | 0.0 | 0.0 |
| Full Hybrid Fusion (v3.0) | 27 | 0 | 16 | 1.0 | 0.6279 | 0.7714 | 1.94 |
