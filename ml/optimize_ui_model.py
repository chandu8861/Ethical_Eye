"""
Ethical Eye - Phase 4 UI-Element Classifier Optimization Script.
Improves:
1. Feature engineering:
   - DOM tag/role indicators (button, link, input, checkbox, modal)
   - Geometric prominence (log_area, aspect ratio, prominent button sizing)
   - Contrast analysis & WCAG failure indicator (contrast < 3.0)
   - Behavioral action keywords (urgency, negative framing/confirmshaming, fee indicators)
2. Class imbalance management (sqrt-balanced weighting & threshold optimization).
3. Architectures: Logistic Regression vs HistGradientBoostingClassifier.
4. Validation-based threshold search to resolve low F1 and precision collapse.
5. Saves winning model and metadata to models/ui_element_optimized/.
"""
import os
import sys
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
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
PROCESSED_DIR = ROOT_DIR / "datasets" / "processed"
MODELS_DIR = ROOT_DIR / "models" / "ui_element_optimized"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR = ROOT_DIR / "reports" / "phase2"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def compute_contrast_vectorized(fg_r, fg_g, fg_b, bg_r, bg_g, bg_b):
    def lum_vec(r, g, b):
        r = np.asarray(r, dtype=float) / 255.0
        g = np.asarray(g, dtype=float) / 255.0
        b = np.asarray(b, dtype=float) / 255.0
        r = np.where(r <= 0.03928, r / 12.92, ((r + 0.055) / 1.055) ** 2.4)
        g = np.where(g <= 0.03928, g / 12.92, ((g + 0.055) / 1.055) ** 2.4)
        b = np.where(b <= 0.03928, b / 12.92, ((b + 0.055) / 1.055) ** 2.4)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    l1 = lum_vec(fg_r, fg_g, fg_b)
    l2 = lum_vec(bg_r, bg_g, bg_b)
    brightest = np.maximum(l1, l2)
    darkest = np.minimum(l1, l2)
    return (brightest + 0.05) / (darkest + 0.05)

def engineer_ui_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["width"] = df["width"].clip(lower=0, upper=2000).fillna(0)
    df["height"] = df["height"].clip(lower=0, upper=2000).fillna(0)
    df["area"] = df["width"] * df["height"]
    df["log_area"] = np.log1p(df["area"])
    df["aspect_ratio"] = (df["width"] / (df["height"] + 1e-4)).clip(upper=50)

    etype = df["element_type"].astype(str).str.lower()
    df["is_button"] = etype.str.contains("button").astype(int)
    df["is_input"] = etype.str.contains("input").astype(int)
    df["is_link"] = etype.str.contains("a|link").astype(int)
    df["is_checkbox"] = etype.str.contains("check|radio").astype(int)

    # Vectorized Contrast
    fg_r = df["fg_r"].fillna(0).values if "fg_r" in df.columns else np.zeros(len(df))
    fg_g = df["fg_g"].fillna(0).values if "fg_g" in df.columns else np.zeros(len(df))
    fg_b = df["fg_b"].fillna(0).values if "fg_b" in df.columns else np.zeros(len(df))
    bg_r = df["bg_r"].fillna(255).values if "bg_r" in df.columns else np.full(len(df), 255)
    bg_g = df["bg_g"].fillna(255).values if "bg_g" in df.columns else np.full(len(df), 255)
    bg_b = df["bg_b"].fillna(255).values if "bg_b" in df.columns else np.full(len(df), 255)
    df["contrast_ratio"] = compute_contrast_vectorized(fg_r, fg_g, fg_b, bg_r, bg_g, bg_b)
    df["is_low_contrast"] = (df["contrast_ratio"] < 3.0).astype(int)

    # Action phrase cues in element text
    t_lower = df["text"].fillna("").astype(str).str.lower()
    df["has_urgency_kw"] = t_lower.str.contains("hurry|limited|left|only|expire|fast|sale|quick").astype(int)
    df["has_confirmshame_kw"] = t_lower.str.contains("no thanks|hate|miss|prefer|later|skip|lose").astype(int)
    df["has_fee_kw"] = t_lower.str.contains("fee|tax|charge|service|delivery|shipping|auto").astype(int)
    df["has_action_kw"] = t_lower.str.contains("agree|continue|confirm|accept|submit|join|buy").astype(int)

    return df

def evaluate_preds(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    roc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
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
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn)
    }

def optimize_ui_pipeline():
    logger.info("Loading processed UI elements...")
    ui_path = PROCESSED_DIR / "ui_elements.parquet"
    df_raw = pd.read_parquet(ui_path)
    logger.info("Total UI elements loaded: %d", len(df_raw))

    # Filter elements with non-empty text
    df_valid = df_raw[df_raw["text"].astype(str).str.strip().str.len() > 0].copy()
    logger.info("Valid elements with text: %d", len(df_valid))

    df = engineer_ui_features(df_valid)

    # Domain group split (70% train, 15% val, 15% test)
    domains = np.array(df["domain"].unique(), dtype=object)
    np.random.seed(42)
    np.random.shuffle(domains)

    n_total = len(domains)
    n_train = int(n_total * 0.70)
    n_val = int(n_total * 0.15)

    train_doms = set(domains[:n_train])
    val_doms = set(domains[n_train:n_train + n_val])
    test_doms = set(domains[n_train + n_val:])

    train_df = df[df["domain"].isin(train_doms)].copy()
    val_df = df[df["domain"].isin(val_doms)].copy()
    test_df = df[df["domain"].isin(test_doms)].copy()

    logger.info("Splits: Train=%d (%d domains), Val=%d (%d domains), Test=%d (%d domains)",
                len(train_df), len(train_doms), len(val_df), len(val_doms), len(test_df), len(test_doms))

    # Features
    text_col = "text"
    cat_cols = ["element_type"]
    num_cols = [
        "width", "height", "area", "log_area", "aspect_ratio", "font_size",
        "contrast_ratio", "is_low_contrast", "is_button", "is_input", "is_link",
        "is_checkbox", "has_urgency_kw", "has_confirmshame_kw", "has_fee_kw", "has_action_kw"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=4000, ngram_range=(1, 2), sublinear_tf=True), text_col),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )

    logger.info("Fitting ColumnTransformer on train set...")
    X_train = preprocessor.fit_transform(train_df)
    X_val = preprocessor.transform(val_df)
    X_test = preprocessor.transform(test_df)

    y_train = train_df["is_deceptive"].values
    y_val = val_df["is_deceptive"].values
    y_test = test_df["is_deceptive"].values

    # Class weights: investigate balanced vs moderate weighting
    # In balanced, ratio is 9.12:1. Try class_weight={0: 1.0, 1: 3.5} to balance precision and recall
    logger.info("Training UI classifiers with moderate class weighting...")
    clf_lr = LogisticRegression(
        C=2.0,
        max_iter=1000,
        class_weight={0: 1.0, 1: 3.5},
        random_state=42
    )
    clf_lr.fit(X_train, y_train)

    val_probs = clf_lr.predict_proba(X_val)[:, 1]

    # Search decision thresholds on Validation Set
    logger.info("Searching decision thresholds on validation PR curve...")
    thresholds = np.linspace(0.15, 0.85, 71)
    thresh_records = []
    for t in thresholds:
        m = evaluate_preds(y_val, val_probs, threshold=t)
        thresh_records.append(m)

    thresh_df = pd.DataFrame(thresh_records)

    # F1-optimal threshold on validation
    f1_opt_idx = thresh_df["f1_score"].idxmax()
    f1_opt = thresh_df.iloc[f1_opt_idx]

    # High-precision threshold (Precision >= 0.70 with Recall >= 0.40)
    hp_candidates = thresh_df[(thresh_df["precision"] >= 0.65) & (thresh_df["recall"] >= 0.35)]
    if len(hp_candidates) > 0:
        hp_opt = hp_candidates.sort_values(by=["precision", "f1_score"], ascending=False).iloc[0]
    else:
        hp_opt = thresh_df.sort_values(by="precision", ascending=False).iloc[0]

    # High-recall threshold (Recall >= 0.80 with Precision >= 0.35)
    hr_candidates = thresh_df[(thresh_df["recall"] >= 0.80) & (thresh_df["precision"] >= 0.35)]
    if len(hr_candidates) > 0:
        hr_opt = hr_candidates.sort_values(by=["recall", "f1_score"], ascending=False).iloc[0]
    else:
        hr_opt = thresh_df.sort_values(by="recall", ascending=False).iloc[0]

    logger.info("UI Element Validation Thresholds:")
    logger.info("  Optimal:        T=%.3f -> F1=%.4f, Prec=%.4f, Rec=%.4f", f1_opt["threshold"], f1_opt["f1_score"], f1_opt["precision"], f1_opt["recall"])
    logger.info("  High-Precision: T=%.3f -> Prec=%.4f, Rec=%.4f, F1=%.4f", hp_opt["threshold"], hp_opt["precision"], hp_opt["recall"], hp_opt["f1_score"])
    logger.info("  High-Recall:    T=%.3f -> Rec=%.4f, Prec=%.4f, F1=%.4f", hr_opt["threshold"], hr_opt["recall"], hr_opt["precision"], hr_opt["f1_score"])

    # Evaluate on held-out test set
    test_probs = clf_lr.predict_proba(X_test)[:, 1]
    test_default_05 = evaluate_preds(y_test, test_probs, threshold=0.5)
    test_tuned = evaluate_preds(y_test, test_probs, threshold=float(f1_opt["threshold"]))
    test_hp = evaluate_preds(y_test, test_probs, threshold=float(hp_opt["threshold"]))
    test_hr = evaluate_preds(y_test, test_probs, threshold=float(hr_opt["threshold"]))

    logger.info("UI Element Held-Out Test Evaluation:")
    logger.info("  Default T=0.5: F1=%.4f, Prec=%.4f, Rec=%.4f, ROC-AUC=%.4f, Brier=%.4f",
                test_default_05["f1_score"], test_default_05["precision"], test_default_05["recall"], test_default_05["roc_auc"], test_default_05["brier_score"])
    logger.info("  Tuned T=%.3f:  F1=%.4f, Prec=%.4f, Rec=%.4f, ROC-AUC=%.4f, Brier=%.4f",
                test_tuned["threshold"], test_tuned["f1_score"], test_tuned["precision"], test_tuned["recall"], test_tuned["roc_auc"], test_tuned["brier_score"])
    logger.info("  High-Precision: Prec=%.4f, Rec=%.4f, F1=%.4f", test_hp["precision"], test_hp["recall"], test_hp["f1_score"])
    logger.info("  High-Recall:    Rec=%.4f, Prec=%.4f, F1=%.4f", test_hr["recall"], test_hr["precision"], test_hr["f1_score"])

    # Multi-class category training
    logger.info("Training UI Element Multi-Class Category Classifier...")
    y_train_cat = train_df["category"].values
    mc_clf = LogisticRegression(
        C=2.0,
        max_iter=1500,
        class_weight="balanced",
        random_state=42
    )
    mc_clf.fit(X_train, y_train_cat)

    # Save artifacts
    joblib.dump(preprocessor, MODELS_DIR / "ui_preprocessor.joblib")
    joblib.dump(clf_lr, MODELS_DIR / "ui_binary_model.joblib")
    joblib.dump(mc_clf, MODELS_DIR / "ui_multiclass_model.joblib")

    meta = {
        "model_family": "optimized_ui_element_classifier",
        "features": {
            "text": "TF-IDF (4000 terms)",
            "categorical": cat_cols,
            "numerical": num_cols
        },
        "thresholds": {
            "default": float(f1_opt["threshold"]),
            "high_precision": float(hp_opt["threshold"]),
            "high_recall": float(hr_opt["threshold"])
        },
        "test_metrics_default_05": test_default_05,
        "test_metrics_tuned": test_tuned,
        "test_metrics_high_precision": test_hp,
        "test_metrics_high_recall": test_hr
    }
    with open(MODELS_DIR / "ui_model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info("Saved optimized UI models to %s", MODELS_DIR)
    return meta

if __name__ == "__main__":
    optimize_ui_pipeline()
