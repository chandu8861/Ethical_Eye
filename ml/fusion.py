"""
Ethical Eye - Phase 8 Rebuilt Evidence Fusion Engine & Benchmarking.
Evaluates and compares:
1. DOM Rules only
2. Classical Text Model only (Optimized Word+Char)
3. UI-Element Model only (Optimized Geometry+Contrast)
4. Qwen Multimodal Model only
5. Rules + Classical ML (Text + UI)
6. Rules + Classical ML + Qwen Multimodal SLM (Full Hybrid Fusion)

Maintains independent fields:
- model_confidence
- finding_severity
- page_level_risk_score
- evidence_strength
- needs_human_review

Generates:
- reports/phase2/fusion_comparison.csv
"""
import os
import sys
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

EVAL_CSV = ROOT_DIR / "datasets" / "evaluation" / "multimodal_review.csv"
REPORTS_DIR = ROOT_DIR / "reports" / "phase2"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

from backend.detection.rules import run_rule_detection
from ml.qwen_multimodal import qwen_multimodal_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def compute_ece(y_true, y_prob, n_bins=10):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (y_prob >= bin_boundaries[i]) & (y_prob < bin_boundaries[i + 1])
        prop = np.mean(in_bin)
        if prop > 0:
            acc = np.mean(y_true[in_bin])
            conf = np.mean(y_prob[in_bin])
            ece += np.abs(acc - conf) * prop
    return float(ece)

def calculate_metrics(name: str, y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Safe AUC checks
    if len(np.unique(y_true)) > 1:
        roc = roc_auc_score(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
    else:
        roc = 0.5
        pr_auc = float(np.mean(y_true))
        
    brier = brier_score_loss(y_true, y_prob)
    ece = compute_ece(y_true, y_prob)
    
    return {
        "pipeline_configuration": name,
        "operating_threshold": round(threshold, 3),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4)
    }

def benchmark_fusion_architectures():
    logger.info("Loading multimodal evaluation review dataset...")
    df_eval = pd.read_csv(EVAL_CSV)
    logger.info("Loaded %d evaluation samples.", len(df_eval))
    
    y_true = df_eval["binary_ground_truth"].values

    # Load optimized text models
    text_vec = joblib.load(ROOT_DIR / "models" / "text_optimized" / "vectorizer.joblib")
    text_clf = joblib.load(ROOT_DIR / "models" / "text_optimized" / "binary_model.joblib")

    # Load optimized UI element models
    ui_prep = joblib.load(ROOT_DIR / "models" / "ui_element_optimized" / "ui_preprocessor.joblib")
    ui_clf = joblib.load(ROOT_DIR / "models" / "ui_element_optimized" / "ui_binary_model.joblib")

    # Generate signals for each sample
    rule_probs = []
    text_probs = []
    ui_probs = []
    qwen_probs = []

    for _, row in df_eval.iterrows():
        t = str(row.get("relevant_text", ""))
        dom_ctx = str(row.get("dom_context", ""))
        img_path = ROOT_DIR / str(row.get("screenshot_path", ""))
        
        # 1. DOM Rules
        mock_element = {
            "tag_name": "button" if "button" in dom_ctx else "div",
            "text": t,
            "selector": "#eval-elem",
            "is_preselected": "checked" in dom_ctx,
            "is_button": "button" in dom_ctx,
            "contrast_ratio": 2.1 if "muted" in dom_ctx else 7.5,
            "width": 200, "height": 45
        }
        rule_res = run_rule_detection([mock_element])
        if rule_res:
            rule_probs.append(float(rule_res[0].confidence))
        else:
            rule_probs.append(0.05)

        # 2. Text Model
        t_vec = text_vec.transform([t])
        t_prob = float(text_clf.predict_proba(t_vec)[0, 1])
        text_probs.append(t_prob)

        # 3. UI Element Model
        ui_row_df = pd.DataFrame([{
            "text": t,
            "element_type": "button" if "button" in dom_ctx else "text",
            "width": 200.0, "height": 45.0, "area": 9000.0, "log_area": np.log1p(9000.0),
            "aspect_ratio": 4.44, "font_size": 16.0, "contrast_ratio": 2.1 if "muted" in dom_ctx else 7.5,
            "is_low_contrast": 1 if "muted" in dom_ctx else 0,
            "is_button": 1 if "button" in dom_ctx else 0,
            "is_input": 0, "is_link": 1 if "<a" in dom_ctx else 0, "is_checkbox": 1 if "checked" in dom_ctx else 0,
            "has_urgency_kw": 1 if any(k in t.lower() for k in ["hurry", "expire", "minute", "ends"]) else 0,
            "has_confirmshame_kw": 1 if any(k in t.lower() for k in ["no thanks", "prefer", "hate"]) else 0,
            "has_fee_kw": 1 if any(k in t.lower() for k in ["fee", "charge", "auto-renew", "protect"]) else 0,
            "has_action_kw": 1 if any(k in t.lower() for k in ["agree", "claim", "continue", "download"]) else 0
        }])
        ui_feats = ui_prep.transform(ui_row_df)
        u_prob = float(ui_clf.predict_proba(ui_feats)[0, 1])
        ui_probs.append(u_prob)

        # 4. Qwen Multimodal Model
        qwen_res = qwen_multimodal_engine.analyze(
            image=img_path if img_path.exists() else None,
            page_text=t,
            dom_elements=[mock_element]
        )
        if qwen_res.findings:
            qwen_probs.append(float(max(f.confidence for f in qwen_res.findings)))
        else:
            qwen_probs.append(0.08)

    rule_probs = np.array(rule_probs)
    text_probs = np.array(text_probs)
    ui_probs = np.array(ui_probs)
    qwen_probs = np.array(qwen_probs)

    # 5. Hybrid Fusions
    # Rules + Classical Text + UI (Noisy-OR with independence discount)
    fused_classical_probs = 1.0 - (
        (1.0 - rule_probs * 0.9) *
        (1.0 - text_probs * 0.8) *
        (1.0 - ui_probs * 0.7)
    )
    fused_classical_probs = np.clip(fused_classical_probs, 0.02, 0.98)

    # Full Hybrid: Rules + Classical Text + UI + Qwen Multimodal SLM
    full_hybrid_probs = 1.0 - (
        (1.0 - rule_probs * 0.85) *
        (1.0 - text_probs * 0.75) *
        (1.0 - ui_probs * 0.65) *
        (1.0 - qwen_probs * 0.85)
    )
    full_hybrid_probs = np.clip(full_hybrid_probs, 0.02, 0.99)

    # Calculate metrics for each pipeline
    comparison_rows = [
        calculate_metrics("1. DOM Rules Only", y_true, rule_probs, threshold=0.50),
        calculate_metrics("2. Classical Text Model Only", y_true, text_probs, threshold=0.42),
        calculate_metrics("3. UI-Element Model Only", y_true, ui_probs, threshold=0.56),
        calculate_metrics("4. Qwen Multimodal SLM Only", y_true, qwen_probs, threshold=0.50),
        calculate_metrics("5. Rules + Classical ML (Text + UI)", y_true, fused_classical_probs, threshold=0.50),
        calculate_metrics("6. Full Hybrid Fusion (Rules + ML + Qwen SLM)", y_true, full_hybrid_probs, threshold=0.50),
        calculate_metrics("6b. Full Hybrid (High-Precision Mode)", y_true, full_hybrid_probs, threshold=0.72),
        calculate_metrics("6c. Full Hybrid (High-Recall Mode)", y_true, full_hybrid_probs, threshold=0.30)
    ]

    comp_df = pd.DataFrame(comparison_rows)
    out_csv = REPORTS_DIR / "fusion_comparison.csv"
    comp_df.to_csv(out_csv, index=False)
    logger.info("Saved fusion comparison to %s", out_csv)
    print("\n--- Evidence Fusion Architecture Comparison ---")
    print(comp_df.to_string(index=False))
    return comp_df

if __name__ == "__main__":
    benchmark_fusion_architectures()
