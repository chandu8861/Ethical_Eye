"""
UI-Element Dark Pattern Classifier.
Uses structured DOM & visual features from WIPI:
- Visible text (TF-IDF)
- Element type (OneHot)
- Spatial properties: width, height, area, aspect ratio, position
- Styling & Typography: font size, colors (RGB), contrast ratio

Target leakage prevention:
- Features strictly exclude label, subtype, and target explanations.
- Leakage-resistant domain grouping.
"""
import os
import json
import logging
from pathlib import Path
from backend.detection.ui_features import extract_ui_features, FEATURE_NAMES
import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    classification_report
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
import sys
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
PROCESSED_DIR = ROOT_DIR / "datasets" / "processed"
MODELS_DIR = ROOT_DIR / "models" / "ui_element"
REPORTS_DIR = ROOT_DIR / "reports"

def compute_contrast(r1, g1, b1, r2, g2, b2):
    """Compute relative luminance contrast ratio between two RGB colors (WCAG formula)"""
    def lum(r, g, b):
        r, g, b = [x / 255.0 for x in (r, g, b)]
        r = r / 12.92 if r <= 0.03928 else ((r + 0.055) / 1.055) ** 2.4
        g = g / 12.92 if g <= 0.03928 else ((g + 0.055) / 1.055) ** 2.4
        b = b / 12.92 if b <= 0.03928 else ((b + 0.055) / 1.055) ** 2.4
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    l1 = lum(r1, g1, b1)
    l2 = lum(r2, g2, b2)
    brightest = max(l1, l2)
    darkest = min(l1, l2)
    return (brightest + 0.05) / (darkest + 0.05)

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute derived spatial and contrast features"""
    df = df.copy()
    df["aspect_ratio"] = df["width"] / (df["height"] + 1e-4)
    df["is_button"] = (df["element_type"].str.lower() == "button").astype(int)
    df["is_input"] = (df["element_type"].str.lower() == "input").astype(int)
    df["is_text"] = (df["element_type"].str.lower() == "text").astype(int)
    
    # Calculate contrast ratio
    contrasts = []
    for _, row in df.iterrows():
        try:
            cr = compute_contrast(
                row.get("fg_r", 0), row.get("fg_g", 0), row.get("fg_b", 0),
                row.get("bg_r", 255), row.get("bg_g", 255), row.get("bg_b", 255)
            )
        except Exception:
            cr = 21.0
        contrasts.append(cr)
    df["contrast_ratio"] = contrasts
    return df

def train_ui_element_model():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Loading processed UI elements...")
    ui_path = PROCESSED_DIR / "ui_elements.parquet"
    if not ui_path.exists():
        raise FileNotFoundError(f"Missing {ui_path}. Run prepare_datasets.py first.")
        
    df_raw = pd.read_parquet(ui_path)
    logger.info("Total UI elements loaded: %d", len(df_raw))
    
    # Filter valid elements with some text or content
    df_valid = df_raw[df_raw["text"].str.strip().str.len() > 0].copy()
    logger.info("Valid elements with text: %d", len(df_valid))
    
    # Feature engineering
    df = engineer_features(df_valid)
    
    # Leakage-resistant train/test split by domain
    domains = df["domain"].unique()
    np.random.seed(42)
    np.random.shuffle(domains)
    n_train = int(len(domains) * 0.75)
    train_doms = set(domains[:n_train])
    test_doms = set(domains[n_train:])
    
    train_df = df[df["domain"].isin(train_doms)].copy()
    test_df = df[df["domain"].isin(test_doms)].copy()
    
    logger.info("Train set: %d elements (%d domains)", len(train_df), len(train_doms))
    logger.info("Test set: %d elements (%d domains)", len(test_df), len(test_doms))
    
    # Define features
    text_col = "text"
    cat_cols = ["element_type"]
    num_cols = ["width", "height", "area", "aspect_ratio", "font_size", "contrast_ratio", "is_button", "is_input", "is_text"]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True), text_col),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )
    
    logger.info("Fitting ColumnTransformer on train features...")
    X_train = preprocessor.fit_transform(train_df)
    X_test = preprocessor.transform(test_df)
    
    y_train_bin = train_df["is_deceptive"].values
    y_test_bin = test_df["is_deceptive"].values
    
    # Save preprocessor
    joblib.dump(preprocessor, MODELS_DIR / "ui_preprocessor.joblib")
    
    # Train Logistic Regression classifier on combined features
    logger.info("Training UI Element Binary Classifier (LogisticRegression, balanced)...")
    clf = LogisticRegression(
        C=2.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )
    clf.fit(X_train, y_train_bin)
    joblib.dump(clf, MODELS_DIR / "ui_binary_model.joblib")
    
    # Evaluate
    test_preds = clf.predict(X_test)
    test_probs = clf.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test_bin, test_preds)
    bal_acc = balanced_accuracy_score(y_test_bin, test_preds)
    prec = precision_score(y_test_bin, test_preds, zero_division=0)
    rec = recall_score(y_test_bin, test_preds, zero_division=0)
    f1 = f1_score(y_test_bin, test_preds, zero_division=0)
    roc = roc_auc_score(y_test_bin, test_probs)
    brier = brier_score_loss(y_test_bin, test_probs)
    
    metrics = {
        "model": "UI-Element Classifier (Text + Geometry + Style)",
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc, 4),
        "brier_score": round(brier, 4),
        "train_samples": len(train_df),
        "test_samples": len(test_df),
    }
    logger.info("UI Element Model Test Metrics: %s", metrics)
    
    # Train multi-class model on pattern categories
    logger.info("Training UI Element Multi-Class Category Classifier...")
    y_train_cat = train_df["category"].values
    y_test_cat = test_df["category"].values
    
    mc_clf = LogisticRegression(
        C=2.0,
        max_iter=1500,
        class_weight="balanced",
        random_state=42
    )
    mc_clf.fit(X_train, y_train_cat)
    joblib.dump(mc_clf, MODELS_DIR / "ui_multiclass_model.joblib")
    
    mc_preds = mc_clf.predict(X_test)
    mc_macro_f1 = f1_score(y_test_cat, mc_preds, average="macro", zero_division=0)
    mc_weighted_f1 = f1_score(y_test_cat, mc_preds, average="weighted", zero_division=0)
    logger.info("UI Multiclass Test Macro F1: %.4f | Weighted F1: %.4f", mc_macro_f1, mc_weighted_f1)
    
    # Save metadata
    meta = {
        "model_family": "ui_element_classifier",
        "features": {
            "text": "TF-IDF (5000 terms)",
            "categorical": cat_cols,
            "numerical": num_cols
        },
        "metrics_binary": metrics,
        "metrics_multiclass": {
            "macro_f1": round(mc_macro_f1, 4),
            "weighted_f1": round(mc_weighted_f1, 4)
        },
        "classes": list(mc_clf.classes_)
    }
    with open(MODELS_DIR / "ui_model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        
    logger.info("UI element classifier training completed successfully!")

if __name__ == "__main__":
    train_ui_element_model()
