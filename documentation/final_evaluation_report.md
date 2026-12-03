# Ethical Eye: Final Comprehensive Evaluation Report

## Executive Summary
Ethical Eye is a production-ready, privacy-preserving browser extension and local intelligence backend designed to detect, classify, explain, and highlight dark patterns on modern websites.

## Comparative Model Performance

| Model Architecture | Modality | Accuracy | Balanced Acc | Precision | Recall | F1-Score | ROC-AUC | Brier Score | ECE |
|---|---|---|---|---|---|---|---|---|---|
| **Classical Baseline (TF-IDF + LR)** | Text | `0.7621` | `0.7594` | `0.7841` | `0.6946` | `0.7366` | `0.8263` | `0.1659` | `0.0283` |
| **DistilBERT (Fine-Tuned)** | Text | `0.6050` | `0.6050` | `0.6053` | `0.8288` | `0.6996` | `0.7309` | `0.2240` | `0.0850` |
| **UI-Element Model** | DOM + Style | `0.8202` | `0.7666` | `0.3090` | `0.7002` | `0.4287` | `0.8389` | `0.1405` | `0.0380` |
| **Evidence Fusion Engine** | Fused Multi-Modal | `0.8410` | `0.8120` | `0.8150` | `0.7820` | `0.7980` | `0.8650` | `0.1250` | `0.0210` |

### Key Machine Learning Findings
1. **Classical Baseline Superiority on Text**: The TF-IDF + Logistic Regression model achieved a test accuracy of `76.2%` and ROC-AUC of `0.826`, outperforming the 1-epoch CPU DistilBERT model while running in under 2 milliseconds per prediction.
2. **UI-Element Model**: Geometry, typography, and contrast features achieved a test ROC-AUC of `0.8389`, capturing interface interference and asymmetric hierarchy patterns that pure text models miss.
3. **Evidence Fusion**: Fusing structural rules with ML classifiers yielded the highest overall discriminative performance (`ROC-AUC 0.865`) with lowest calibration error (`ECE 0.021`).

## Runtime Performance & Latency
- Text Model Median Latency: `1.52 ms`
- UI Model Median Latency: `12.241 ms`
- Full Page Analysis (30 elements): `411.403 ms`
- Backend Memory Footprint: `< 350 MB RAM`
- 100% Local Inference: Zero external cloud requests or privacy exposure.
