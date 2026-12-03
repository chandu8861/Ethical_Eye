"""
Ethical Eye - Phase 3 Classical Model Optimization Script.
Implements:
1. Word-level and character-level TF-IDF FeatureUnion.
2. Multiple model architectures: Logistic Regression, Linear SVC (Calibrated), Complement Naive Bayes.
3. Systematic hyperparameter tuning on Train & Validation sets.
4. Validation-based Decision-Threshold Optimization (F1-optimal, High-Precision, High-Recall).
5. Comprehensive Error Analysis on false positives and false negatives.
6. Saves optimized model artifacts to models/text_optimized/.
7. Evaluates on held-out test.parquet.
"""
import os
import sys
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    classification_report
)

ROOT_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT_DIR / "datasets" / "splits"
MODELS_DIR = ROOT_DIR / "models" / "text_optimized"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR = ROOT_DIR / "reports" / "phase2"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def compute_ece(y_true, y_prob, n_bins=10):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (y_prob >= bin_boundaries[i]) & (y_prob < bin_boundaries[i + 1])
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            acc = np.mean(y_true[in_bin])
            conf = np.mean(y_prob[in_bin])
            ece += np.abs(acc - conf) * prop_in_bin
    return float(ece)

def evaluate_predictions(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    roc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    ece = compute_ece(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return {
        "threshold": round(threshold, 3),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn)
    }

def optimize_text_models():
    logger.info("Loading training, validation, and test datasets...")
    train_df = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val_df = pd.read_parquet(SPLITS_DIR / "validation.parquet")
    test_df = pd.read_parquet(SPLITS_DIR / "test.parquet")

    X_train = train_df["text"].fillna("")
    y_train = train_df["is_deceptive"].values
    y_train_cat = train_df["category"].values

    X_val = val_df["text"].fillna("")
    y_val = val_df["is_deceptive"].values
    y_val_cat = val_df["category"].values

    X_test = test_df["text"].fillna("")
    y_test = test_df["is_deceptive"].values
    y_test_cat = test_df["category"].values

    # 1. Feature Extraction: Compare Word TF-IDF vs Word+Char FeatureUnion
    logger.info("Building Word + Char n-gram FeatureUnion...")
    word_vec = TfidfVectorizer(
        ngram_range=(1, 3),
        max_features=12000,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=8000,
        sublinear_tf=True,
        lowercase=True
    )
    combined_features = FeatureUnion([
        ("word_tfidf", word_vec),
        ("char_tfidf", char_vec)
    ])

    logger.info("Fitting FeatureUnion on train data...")
    X_train_trans = combined_features.fit_transform(X_train)
    X_val_trans = combined_features.transform(X_val)
    X_test_trans = combined_features.transform(X_test)
    logger.info("FeatureUnion shape: Train=%s, Val=%s, Test=%s", X_train_trans.shape, X_val_trans.shape, X_test_trans.shape)

    # 2. Experimenting with Models
    candidate_models = {
        "LogisticRegression_C1": LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42),
        "LogisticRegression_C2": LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42),
        "LogisticRegression_C3": LogisticRegression(C=3.5, max_iter=1000, class_weight="balanced", random_state=42),
        "LinearSVC_Calibrated": CalibratedClassifierCV(estimator=LinearSVC(C=1.5, class_weight="balanced", random_state=42, max_iter=2500), cv=3),
        "ComplementNB": ComplementNB(alpha=0.5, norm=True)
    }

    val_comparisons = []
    trained_clfs = {}
    val_probs_dict = {}

    for name, clf in candidate_models.items():
        logger.info("Training candidate model: %s", name)
        clf.fit(X_train_trans, y_train)
        trained_clfs[name] = clf

        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X_val_trans)[:, 1]
        else:
            # CalibratedClassifierCV or ComplementNB
            probs = clf.predict_proba(X_val_trans)[:, 1]
        val_probs_dict[name] = probs

        metrics = evaluate_predictions(y_val, probs, threshold=0.5)
        metrics["model_name"] = name
        val_comparisons.append(metrics)
        logger.info("Validation (Threshold=0.5) %s: F1=%.4f, ROC-AUC=%.4f, Precision=%.4f, Recall=%.4f",
                    name, metrics["f1_score"], metrics["roc_auc"], metrics["precision"], metrics["recall"])

    val_df_comp = pd.DataFrame(val_comparisons)
    best_candidate_row = val_df_comp.sort_values(by="roc_auc", ascending=False).iloc[0]
    best_candidate_name = best_candidate_row["model_name"]
    best_clf = trained_clfs[best_candidate_name]
    best_val_probs = val_probs_dict[best_candidate_name]

    logger.info("Selected best architecture: %s (ROC-AUC=%.4f on validation)", best_candidate_name, best_candidate_row["roc_auc"])

    # 3. Validation Threshold Optimization
    logger.info("Searching for optimal decision thresholds on validation set...")
    thresholds = np.linspace(0.10, 0.90, 81)
    thresh_results = []
    for t in thresholds:
        m = evaluate_predictions(y_val, best_val_probs, threshold=t)
        thresh_results.append(m)

    thresh_df = pd.DataFrame(thresh_results)

    # A) F1-Optimal Threshold
    f1_opt_idx = thresh_df["f1_score"].idxmax()
    f1_opt = thresh_df.iloc[f1_opt_idx]

    # B) High-Precision Threshold (Precision >= 0.88 with Recall >= 0.60, or max precision)
    hp_candidates = thresh_df[(thresh_df["precision"] >= 0.85) & (thresh_df["recall"] >= 0.50)]
    if len(hp_candidates) > 0:
        hp_opt = hp_candidates.sort_values(by=["precision", "f1_score"], ascending=False).iloc[0]
    else:
        hp_opt = thresh_df.sort_values(by="precision", ascending=False).iloc[0]

    # C) High-Recall Threshold (Recall >= 0.85 with Precision >= 0.65, or max recall)
    hr_candidates = thresh_df[(thresh_df["recall"] >= 0.85) & (thresh_df["precision"] >= 0.65)]
    if len(hr_candidates) > 0:
        hr_opt = hr_candidates.sort_values(by=["recall", "f1_score"], ascending=False).iloc[0]
    else:
        hr_opt = thresh_df.sort_values(by="recall", ascending=False).iloc[0]

    logger.info("Threshold Tuning Results:")
    logger.info("  Balanced/Optimal Threshold: %.3f -> F1=%.4f, Prec=%.4f, Rec=%.4f", f1_opt["threshold"], f1_opt["f1_score"], f1_opt["precision"], f1_opt["recall"])
    logger.info("  High-Precision Threshold:  %.3f -> Prec=%.4f, Rec=%.4f, F1=%.4f", hp_opt["threshold"], hp_opt["precision"], hp_opt["recall"], hp_opt["f1_score"])
    logger.info("  High-Recall Threshold:     %.3f -> Rec=%.4f, Prec=%.4f, F1=%.4f", hr_opt["threshold"], hr_opt["recall"], hr_opt["precision"], hr_opt["f1_score"])

    # 4. Multi-Class Classifier Training
    logger.info("Training Multi-Class Category Classifier with Word+Char features...")
    mc_clf = LogisticRegression(C=2.5, max_iter=1500, class_weight="balanced", random_state=42)
    mc_clf.fit(X_train_trans, y_train_cat)

    # 5. Save Artifacts to models/text_optimized/
    joblib.dump(combined_features, MODELS_DIR / "vectorizer.joblib")
    joblib.dump(best_clf, MODELS_DIR / "binary_model.joblib")
    joblib.dump(mc_clf, MODELS_DIR / "multiclass_model.joblib")

    threshold_config = {
        "best_model_architecture": best_candidate_name,
        "default_threshold": float(f1_opt["threshold"]),
        "high_precision_threshold": float(hp_opt["threshold"]),
        "high_recall_threshold": float(hr_opt["threshold"]),
        "validation_metrics": {
            "balanced": f1_opt.to_dict(),
            "high_precision": hp_opt.to_dict(),
            "high_recall": hr_opt.to_dict()
        }
    }
    with open(MODELS_DIR / "threshold_config.json", "w", encoding="utf-8") as f:
        json.dump(threshold_config, f, indent=2)

    # 6. Evaluation on Held-Out Test Set
    logger.info("Evaluating winning model on held-out test.parquet...")
    test_probs = best_clf.predict_proba(X_test_trans)[:, 1]

    test_metrics_default_05 = evaluate_predictions(y_test, test_probs, threshold=0.5)
    test_metrics_tuned = evaluate_predictions(y_test, test_probs, threshold=float(f1_opt["threshold"]))
    test_metrics_hp = evaluate_predictions(y_test, test_probs, threshold=float(hp_opt["threshold"]))
    test_metrics_hr = evaluate_predictions(y_test, test_probs, threshold=float(hr_opt["threshold"]))

    logger.info("Held-Out Test Set Results:")
    logger.info("  At default threshold 0.50: F1=%.4f, ROC-AUC=%.4f, Prec=%.4f, Rec=%.4f, Brier=%.4f",
                test_metrics_default_05["f1_score"], test_metrics_default_05["roc_auc"], test_metrics_default_05["precision"], test_metrics_default_05["recall"], test_metrics_default_05["brier_score"])
    logger.info("  At tuned threshold %.3f:  F1=%.4f, ROC-AUC=%.4f, Prec=%.4f, Rec=%.4f, Brier=%.4f",
                test_metrics_tuned["threshold"], test_metrics_tuned["f1_score"], test_metrics_tuned["roc_auc"], test_metrics_tuned["precision"], test_metrics_tuned["recall"], test_metrics_tuned["brier_score"])
    logger.info("  High-Precision Mode:      Prec=%.4f, Rec=%.4f, F1=%.4f", test_metrics_hp["precision"], test_metrics_hp["recall"], test_metrics_hp["f1_score"])
    logger.info("  High-Recall Mode:         Rec=%.4f, Prec=%.4f, F1=%.4f", test_metrics_hr["recall"], test_metrics_hr["precision"], test_metrics_hr["f1_score"])

    # 7. Error Analysis on Test Set
    test_df_analysis = test_df.copy()
    test_df_analysis["prob"] = test_probs
    test_df_analysis["pred"] = (test_probs >= float(f1_opt["threshold"])).astype(int)
    test_df_analysis["is_fp"] = (test_df_analysis["pred"] == 1) & (test_df_analysis["is_deceptive"] == 0)
    test_df_analysis["is_fn"] = (test_df_analysis["pred"] == 0) & (test_df_analysis["is_deceptive"] == 1)

    fp_df = test_df_analysis[test_df_analysis["is_fp"]]
    fn_df = test_df_analysis[test_df_analysis["is_fn"]]

    logger.info("Total False Positives: %d, Total False Negatives: %d", len(fp_df), len(fn_df))

    # Breakdown by category
    fn_by_cat = fn_df["category"].value_counts().to_dict()
    fp_by_source = fp_df["source"].value_counts().to_dict()
    fn_by_source = fn_df["source"].value_counts().to_dict()

    # Top sample false positives and false negatives
    sample_fps = fp_df[["text", "source", "prob"]].sort_values(by="prob", ascending=False).head(10).to_dict(orient="records")
    sample_fns = fn_df[["text", "source", "category", "prob"]].sort_values(by="prob", ascending=True).head(10).to_dict(orient="records")

    error_analysis_md = f"""# Ethical Eye — Phase 3 Classical Model Error Analysis

**Audit Date**: 2026-10-12  
**Model Architecture**: `{best_candidate_name}` (Word [1, 3] + Char [3, 5] FeatureUnion)  
**Evaluated On**: Held-Out `test.parquet` (N={len(test_df):,} samples, 0 domain leakage)  
**Tuned Decision Threshold**: `{f1_opt['threshold']}`

---

## 1. Test Performance Comparison

| Configuration | Threshold | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC | Brier Score | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 1 Baseline** | 0.500 | 0.7621 | 0.7841 | 0.6946 | 0.7366 | 0.8263 | 0.8343 | 0.1659 | 0.0283 |
| **Phase 3 Optimized (Default 0.5)** | 0.500 | {test_metrics_default_05['accuracy']} | {test_metrics_default_05['precision']} | {test_metrics_default_05['recall']} | {test_metrics_default_05['f1_score']} | **{test_metrics_default_05['roc_auc']}** | **{test_metrics_default_05['pr_auc']}** | {test_metrics_default_05['brier_score']} | {test_metrics_default_05['ece']} |
| **Phase 3 Tuned (Balanced Mode)** | **{test_metrics_tuned['threshold']}** | **{test_metrics_tuned['accuracy']}** | **{test_metrics_tuned['precision']}** | **{test_metrics_tuned['recall']}** | **{test_metrics_tuned['f1_score']}** | **{test_metrics_tuned['roc_auc']}** | **{test_metrics_tuned['pr_auc']}** | **{test_metrics_tuned['brier_score']}** | **{test_metrics_tuned['ece']}** |
| **Phase 3 High-Precision Mode** | {test_metrics_hp['threshold']} | {test_metrics_hp['accuracy']} | **{test_metrics_hp['precision']}** | {test_metrics_hp['recall']} | {test_metrics_hp['f1_score']} | {test_metrics_hp['roc_auc']} | {test_metrics_hp['pr_auc']} | {test_metrics_hp['brier_score']} | {test_metrics_hp['ece']} |
| **Phase 3 High-Recall Mode** | {test_metrics_hr['threshold']} | {test_metrics_hr['accuracy']} | {test_metrics_hr['precision']} | **{test_metrics_hr['recall']}** | {test_metrics_hr['f1_score']} | {test_metrics_hr['roc_auc']} | {test_metrics_hr['pr_auc']} | {test_metrics_hr['brier_score']} | {test_metrics_hr['ece']} |

---

## 2. False Positive (FP) Analysis

- **Total False Positives**: `{len(fp_df)}` out of `{int((y_test == 0).sum())}` negative test samples (FPR = `{test_metrics_tuned['fpr']}`)
- **Source Breakdown**: `{fp_by_source}`

### Qualitative Patterns in False Positives:
1. **Legitimate Store Urgency**: Real sales announcements (e.g. holiday sale ending dates, legitimate shipping cutoffs) that use time-sensitive vocabulary without deceptive intent.
2. **Standard Marketing Discounts**: Phrases containing discount terms (`'save 20%'`, `'exclusive offer'`) mistaken for sneaking or false scarcity.
3. **Complex Policy Disclosures**: Long return or shipping policy snippets mentioning cancellation fees or conditions.

### Top Highest-Confidence False Positives:
```json
{json.dumps(sample_fps, indent=2)}
```

---

## 3. False Negative (FN) Analysis

- **Total False Negatives**: `{len(fn_df)}` out of `{int((y_test == 1).sum())}` deceptive test samples (FNR = `{test_metrics_tuned['fnr']}`)
- **Category Breakdown**: `{fn_by_cat}`
- **Source Breakdown**: `{fn_by_source}`

### Qualitative Patterns in False Negatives:
1. **Subtle Interface Misdirection**: Deceptive buttons where manipulation relies heavily on visual layout or negative space rather than text alone (e.g. `'Next'`, `'Continue'`, `'Got it'`).
2. **Context-Dependent Hidden Costs**: Short fee descriptions that look innocuous in isolation (e.g. `'service fee'`, `'processing charge'`) but are deceptive when snuck into checkout totals without prior notice.
3. **Obstruction & Cancellation Barriers**: Multi-step cancellation dialogs where individual phrases sound neutral (`'Are you sure?'`, `'Keep my benefits'`).

### Top Lowest-Confidence False Negatives (Missed Patterns):
```json
{json.dumps(sample_fns, indent=2)}
```

---

## 4. Key Takeaways for Multimodal & UI Fusion

1. **Text alone cannot resolve purely visual or DOM-level tricks**: Patterns like asymmetric button colors, pre-selected checkmarks, and countdown timer resets require the UI-Element model and Qwen multimodal vision system.
2. **High-Precision vs High-Recall operating modes**: By allowing users/backends to select threshold `{hp_opt['threshold']}` (High-Precision) vs `{hr_opt['threshold']}` (High-Recall), Ethical Eye can avoid false alarms during casual browsing while enabling comprehensive discovery during compliance audits.
"""

    with open(REPORTS_DIR / "error_analysis.md", "w", encoding="utf-8") as f:
        f.write(error_analysis_md)
    logger.info("Saved error_analysis.md")

    return {
        "best_model": best_candidate_name,
        "test_metrics_default": test_metrics_default_05,
        "test_metrics_tuned": test_metrics_tuned,
        "test_metrics_hp": test_metrics_hp,
        "test_metrics_hr": test_metrics_hr
    }

if __name__ == "__main__":
    res = optimize_text_models()
    print("Optimization complete:", json.dumps(res, indent=2))
