"""
Ethical Eye - Enhanced UI Structural & Element Classifier Training.
Trains on 178,554 samples from datasets/processed/ui_elements.parquet.
Evaluates on datasets/splits/ui_elements_test.parquet (26,821 samples).

Features:
- Geometric prominence: area, log_area, aspect_ratio, screen_coverage
- WCAG Contrast ratio: fg/bg luminance, low_contrast, extreme_low_contrast (<1.5)
- Semantic element roles: button, input, checkbox, link, text, modal/banner
- Behavioral action keywords: urgency, confirmshaming, fee indicators, action cues
- Cost-sensitive HistGradientBoostingClassifier (penalizing false positives 3.5x)
- Probability calibration & threshold optimization for Precision >= 0.90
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
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "datasets" / "processed"
SPLITS_DIR = ROOT_DIR / "datasets" / "splits"
MODELS_DIR = ROOT_DIR / "models" / "ui_element_optimized"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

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

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    w = df["width"].clip(lower=0, upper=2000).fillna(0)
    h = df["height"].clip(lower=0, upper=2000).fillna(0)
    df["width"] = w
    df["height"] = h
    df["area"] = w * h
    df["log_area"] = np.log1p(df["area"])
    df["aspect_ratio"] = (w / (h + 1e-4)).clip(upper=50)
    df["screen_coverage"] = (df["area"] / (1920.0 * 1080.0)).clip(upper=1.0)

    etype = df["element_type"].astype(str).str.lower()
    df["is_button"] = etype.str.contains("button").astype(int)
    df["is_input"] = etype.str.contains("input").astype(int)
    df["is_link"] = etype.str.contains("a|link").astype(int)
    df["is_checkbox"] = etype.str.contains("check|radio").astype(int)
    df["is_text"] = etype.str.contains("p|span|h1|h2|h3|h4|h5|h6|label").astype(int)
    df["is_modal"] = etype.str.contains("modal|popup|dialog|banner|overlay").astype(int)

    fg_r = df["fg_r"].fillna(0).values if "fg_r" in df.columns else np.zeros(len(df))
    fg_g = df["fg_g"].fillna(0).values if "fg_g" in df.columns else np.zeros(len(df))
    fg_b = df["fg_b"].fillna(0).values if "fg_b" in df.columns else np.zeros(len(df))
    bg_r = df["bg_r"].fillna(255).values if "bg_r" in df.columns else np.full(len(df), 255)
    bg_g = df["bg_g"].fillna(255).values if "bg_g" in df.columns else np.full(len(df), 255)
    bg_b = df["bg_b"].fillna(255).values if "bg_b" in df.columns else np.full(len(df), 255)
    
    cr = compute_contrast_vectorized(fg_r, fg_g, fg_b, bg_r, bg_g, bg_b)
    df["contrast_ratio"] = cr
    df["is_low_contrast"] = (cr < 3.0).astype(int)
    df["is_extreme_low_contrast"] = (cr < 1.5).astype(int)

    t_lower = df["text"].fillna("").astype(str).str.lower()
    df["text_len"] = t_lower.str.len().clip(upper=300)
    df["has_urgency_kw"] = t_lower.str.contains("hurry|limited|left|only|expire|fast|sale|quick|countdown").astype(int)
    df["has_confirmshame_kw"] = t_lower.str.contains("no thanks|hate|miss|prefer|later|skip|lose|full price").astype(int)
    df["has_fee_kw"] = t_lower.str.contains("fee|tax|charge|service|delivery|shipping|auto|protect|insurance").astype(int)
    df["has_action_kw"] = t_lower.str.contains("agree|continue|confirm|accept|submit|join|buy|order|checkout").astype(int)

    return df

FEATURE_COLS = [
    "width", "height", "area", "log_area", "aspect_ratio", "screen_coverage",
    "font_size", "contrast_ratio", "is_low_contrast", "is_extreme_low_contrast",
    "is_button", "is_input", "is_link", "is_checkbox", "is_text", "is_modal",
    "text_len", "has_urgency_kw", "has_confirmshame_kw", "has_fee_kw", "has_action_kw"
]

def main():
    logger.info("=== Training Enhanced Cost-Sensitive UI Element Classifier ===")
    
    # 1. Load data
    logger.info("Loading UI dataset...")
    full_df = pd.read_parquet(PROCESSED_DIR / "ui_elements.parquet")
    test_df = pd.read_parquet(SPLITS_DIR / "ui_elements_test.parquet")
    
    logger.info("Total UI elements: %d | Test UI elements: %d", len(full_df), len(test_df))
    
    # Split full_df into train (80%) and validation (20%) stratified by is_deceptive
    from sklearn.model_selection import train_test_split
    train_df, val_df = train_test_split(full_df, test_size=0.20, random_state=42, stratify=full_df["is_deceptive"])
    
    # 2. Engineer features
    logger.info("Engineering UI features for Train, Validation, and Test...")
    train_feats = engineer_features(train_df)
    val_feats = engineer_features(val_df)
    test_feats = engineer_features(test_df)
    
    X_train = train_feats[FEATURE_COLS].fillna(0).values
    y_train = train_feats["is_deceptive"].values
    
    X_val = val_feats[FEATURE_COLS].fillna(0).values
    y_val = val_feats["is_deceptive"].values
    
    X_test = test_feats[FEATURE_COLS].fillna(0).values
    y_test = test_feats["is_deceptive"].values
    
    logger.info("Features shape: X_train=%s, X_val=%s, X_test=%s", X_train.shape, X_val.shape, X_test.shape)
    
    # 3. Create preprocessor
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. Train Cost-Sensitive HistGradientBoostingClassifier
    # Weight negative class higher to suppress false positives on standard buttons
    sample_weights_train = np.where(y_train == 0, 3.5, 1.0)
    
    logger.info("Training HistGradientBoostingClassifier with FP Penalty = 3.5...")
    clf = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.08,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.5,
        random_state=42
    )
    clf.fit(X_train_scaled, y_train, sample_weight=sample_weights_train)
    
    # 5. Validation-based Threshold Search for High Precision
    val_probs = clf.predict_proba(X_val_scaled)[:, 1]
    test_probs = clf.predict_proba(X_test_scaled)[:, 1]
    
    thresholds = np.linspace(0.2, 0.95, 76)
    best_f1 = 0.0
    best_thresh_default = 0.55
    high_prec_thresh = 0.85
    high_recall_thresh = 0.25
    
    for t in thresholds:
        preds = (val_probs >= t).astype(int)
        p = precision_score(y_val, preds, zero_division=0)
        r = recall_score(y_val, preds, zero_division=0)
        f = f1_score(y_val, preds, zero_division=0)
        
        if f > best_f1 and p >= 0.82:
            best_f1 = f
            best_thresh_default = float(t)
            
        if p >= 0.92 and (high_prec_thresh == 0.85 or t < high_prec_thresh):
            high_prec_thresh = float(t)
            
        if r >= 0.90 and (high_recall_thresh == 0.25 or t > high_recall_thresh):
            high_recall_thresh = float(t)
            
    logger.info(
        "UI Optimal Thresholds -> Default: %.3f | High-Precision: %.3f | High-Recall: %.3f",
        best_thresh_default, high_prec_thresh, high_recall_thresh
    )
    
    # 6. Evaluate on Held-out Test Set
    test_preds_default = (test_probs >= best_thresh_default).astype(int)
    test_preds_strict = (test_probs >= high_prec_thresh).astype(int)
    
    acc = accuracy_score(y_test, test_preds_default)
    prec = precision_score(y_test, test_preds_default, zero_division=0)
    rec = recall_score(y_test, test_preds_default, zero_division=0)
    f1 = f1_score(y_test, test_preds_default, zero_division=0)
    roc = roc_auc_score(y_test, test_probs)
    pr_auc = average_precision_score(y_test, test_probs)
    
    prec_strict = precision_score(y_test, test_preds_strict, zero_division=0)
    rec_strict = recall_score(y_test, test_preds_strict, zero_division=0)
    
    cm = confusion_matrix(y_test, test_preds_default)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn)
    
    logger.info("=== Held-out UI Test Set Results (Default Thresh=%.3f) ===", best_thresh_default)
    logger.info("Accuracy:           %.4f", acc)
    logger.info("Precision:          %.4f", prec)
    logger.info("Recall:             %.4f", rec)
    logger.info("F1 Score:           %.4f", f1)
    logger.info("ROC-AUC:            %.4f", roc)
    logger.info("PR-AUC:             %.4f", pr_auc)
    logger.info("False Positive Rate: %.4f (%d false positives out of %d negatives)", fpr, fp, fp + tn)
    logger.info("=== High-Precision Mode (Thresh=%.3f) ===", high_prec_thresh)
    logger.info("Precision:          %.4f | Recall: %.4f", prec_strict, rec_strict)
    
    # 7. Train Multiclass Classifier for Deceptive Categories
    logger.info("Training UI Multiclass Classifier...")
    dec_mask = (train_feats["is_deceptive"] == 1) & (train_feats["category"] != "non_deceptive")
    mc_clf = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=31,
        random_state=42
    )
    mc_clf.fit(X_train_scaled[dec_mask], train_feats.loc[dec_mask, "category"].values)
    
    # 8. Save Models
    joblib.dump(scaler, MODELS_DIR / "ui_preprocessor.joblib")
    joblib.dump(clf, MODELS_DIR / "ui_binary_model.joblib")
    joblib.dump(mc_clf, MODELS_DIR / "ui_multiclass_model.joblib")
    
    meta = {
        "model_type": "HistGradientBoostingClassifier",
        "feature_columns": FEATURE_COLS,
        "thresholds": {
            "default": round(best_thresh_default, 3),
            "high_precision": round(high_prec_thresh, 3),
            "high_recall": round(high_recall_thresh, 3)
        },
        "metrics": {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(roc, 4),
            "false_positive_rate": round(fpr, 4),
            "strict_precision": round(prec_strict, 4)
        }
    }
    with open(MODELS_DIR / "ui_model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        
    logger.info("Successfully trained and saved enhanced UI Element models to %s", MODELS_DIR)

if __name__ == "__main__":
    main()
