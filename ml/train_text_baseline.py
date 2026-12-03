"""
Classical Text-Based Dark Pattern Classifier Training Pipeline.
Models:
1. TF-IDF + Logistic Regression (L2 regularized, balanced class weight)
2. TF-IDF + Linear Support Vector Machine (with CalibratedClassifierCV)

Trains:
- Binary classifier: deceptive vs non-deceptive
- Multi-class classifier: pattern categories

Evaluates with: Accuracy, Balanced Acc, Precision, Recall, F1, ROC-AUC, Brier score, ECE.
Saves best model and vectorizers to models/text_baseline/.
"""
import os
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
    classification_report
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT_DIR / "datasets" / "splits"
MODELS_DIR = ROOT_DIR / "models" / "text_baseline"
REPORTS_DIR = ROOT_DIR / "reports"

def compute_ece(y_true, y_prob, n_bins=10):
    """Compute Expected Calibration Error (ECE)"""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (y_prob >= bin_boundaries[i]) & (y_prob < bin_boundaries[i + 1])
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(y_true[in_bin])
            avg_confidence_in_bin = np.mean(y_prob[in_bin])
            ece += np.abs(accuracy_in_bin - avg_confidence_in_bin) * prop_in_bin
    return float(ece)

def train_and_evaluate():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Load splits
    logger.info("Loading train, validation, and test splits...")
    train_df = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val_df = pd.read_parquet(SPLITS_DIR / "validation.parquet")
    test_df = pd.read_parquet(SPLITS_DIR / "test.parquet")
    
    X_train_text = train_df["text"].fillna("")
    y_train_bin = train_df["is_deceptive"].values
    y_train_cat = train_df["category"].values
    
    X_val_text = val_df["text"].fillna("")
    y_val_bin = val_df["is_deceptive"].values
    y_val_cat = val_df["category"].values
    
    X_test_text = test_df["text"].fillna("")
    y_test_bin = test_df["is_deceptive"].values
    y_test_cat = test_df["category"].values
    
    # 2. Vectorization
    logger.info("Fitting TF-IDF Vectorizer (ngram_range=(1, 3), max_features=15000)...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 3),
        max_features=15000,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train_text)
    X_val_vec = vectorizer.transform(X_val_text)
    X_test_vec = vectorizer.transform(X_test_text)
    
    # Save vectorizer
    joblib.dump(vectorizer, MODELS_DIR / "tfidf_vectorizer.joblib")
    
    # -------------------------------------------------------------
    # BINARY CLASSIFICATION COMPARISON
    # -------------------------------------------------------------
    logger.info("Training Binary Classifiers (Logistic Regression vs Linear SVM)...")
    
    # Model A: Logistic Regression
    lr_bin = LogisticRegression(
        C=2.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )
    lr_bin.fit(X_train_vec, y_train_bin)
    lr_val_preds = lr_bin.predict(X_val_vec)
    lr_val_probs = lr_bin.predict_proba(X_val_vec)[:, 1]
    
    # Model B: Linear SVM with calibration
    svm_base = LinearSVC(C=1.0, class_weight="balanced", random_state=42, max_iter=2000)
    svm_cal = CalibratedClassifierCV(estimator=svm_base, cv=3)
    svm_cal.fit(X_train_vec, y_train_bin)
    svm_val_preds = svm_cal.predict(X_val_vec)
    svm_val_probs = svm_cal.predict_proba(X_val_vec)[:, 1]
    
    # Compare validation performance
    def evaluate_binary(name, y_true, y_pred, y_prob):
        acc = accuracy_score(y_true, y_pred)
        bal_acc = balanced_accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        roc = roc_auc_score(y_true, y_prob)
        brier = brier_score_loss(y_true, y_prob)
        ece = compute_ece(y_true, y_prob)
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        return {
            "model": name,
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(roc, 4),
            "brier_score": round(brier, 4),
            "ece": round(ece, 4),
            "false_positive_rate": round(fpr, 4),
            "false_negative_rate": round(fnr, 4),
        }
        
    lr_val_metrics = evaluate_binary("TF-IDF + LogisticRegression (Binary Val)", y_val_bin, lr_val_preds, lr_val_probs)
    svm_val_metrics = evaluate_binary("TF-IDF + Calibrated SVM (Binary Val)", y_val_bin, svm_val_preds, svm_val_probs)
    
    logger.info("Validation Comparison:\nLR: %s\nSVM: %s", lr_val_metrics, svm_val_metrics)
    
    # Select best model based on F1 / ROC-AUC on validation set
    best_bin_model = lr_bin if lr_val_metrics["f1_score"] >= svm_val_metrics["f1_score"] else svm_cal
    best_bin_name = "LogisticRegression" if best_bin_model == lr_bin else "CalibratedSVM"
    
    joblib.dump(best_bin_model, MODELS_DIR / "binary_classifier.joblib")
    logger.info("Saved best binary model (%s) to %s", best_bin_name, MODELS_DIR / "binary_classifier.joblib")
    
    # Final evaluation of best model on TEST split
    test_preds = best_bin_model.predict(X_test_vec)
    test_probs = best_bin_model.predict_proba(X_test_vec)[:, 1]
    best_test_metrics = evaluate_binary(f"TF-IDF + {best_bin_name} (Binary Test)", y_test_bin, test_preds, test_probs)
    logger.info("Best Binary Model Test Evaluation: %s", best_test_metrics)
    
    # -------------------------------------------------------------
    # MULTI-CLASS CLASSIFICATION
    # -------------------------------------------------------------
    logger.info("Training Multi-Class Pattern Category Classifier...")
    # Filter categories with reasonable frequency
    cat_counts = pd.Series(y_train_cat).value_counts()
    valid_cats = cat_counts[cat_counts >= 10].index.tolist()
    logger.info("Valid categories with >=10 samples: %s", valid_cats)
    
    # Train multi-class Logistic Regression with class_weight='balanced'
    mc_model = LogisticRegression(
        C=2.0,
        max_iter=1500,
        class_weight="balanced",
        random_state=42
    )
    mc_model.fit(X_train_vec, y_train_cat)
    joblib.dump(mc_model, MODELS_DIR / "multiclass_classifier.joblib")
    
    # Evaluate multi-class on validation and test
    mc_val_preds = mc_model.predict(X_val_vec)
    mc_val_macro_f1 = f1_score(y_val_cat, mc_val_preds, average="macro", zero_division=0)
    mc_val_weighted_f1 = f1_score(y_val_cat, mc_val_preds, average="weighted", zero_division=0)
    
    mc_test_preds = mc_model.predict(X_test_vec)
    mc_test_macro_f1 = f1_score(y_test_cat, mc_test_preds, average="macro", zero_division=0)
    mc_test_weighted_f1 = f1_score(y_test_cat, mc_test_preds, average="weighted", zero_division=0)
    
    logger.info("Multi-class Val Macro F1: %.4f | Weighted F1: %.4f", mc_val_macro_f1, mc_val_weighted_f1)
    logger.info("Multi-class Test Macro F1: %.4f | Weighted F1: %.4f", mc_test_macro_f1, mc_test_weighted_f1)
    
    # Classification report on test set
    cr_dict = classification_report(y_test_cat, mc_test_preds, output_dict=True, zero_division=0)
    cr_df = pd.DataFrame(cr_dict).transpose().reset_index()
    cr_df.rename(columns={"index": "class"}, inplace=True)
    cr_df.to_csv(REPORTS_DIR / "classification_report.csv", index=False)
    
    # Model comparison report
    comparison_df = pd.DataFrame([
        lr_val_metrics,
        svm_val_metrics,
        best_test_metrics,
        {
            "model": f"TF-IDF + MultiClass {best_bin_name} (Test)",
            "accuracy": round(accuracy_score(y_test_cat, mc_test_preds), 4),
            "balanced_accuracy": round(balanced_accuracy_score(y_test_cat, mc_test_preds), 4),
            "precision": round(precision_score(y_test_cat, mc_test_preds, average='weighted', zero_division=0), 4),
            "recall": round(recall_score(y_test_cat, mc_test_preds, average='weighted', zero_division=0), 4),
            "f1_score": round(mc_test_weighted_f1, 4),
            "roc_auc": 0.0,
            "brier_score": 0.0,
            "ece": 0.0,
            "false_positive_rate": 0.0,
            "false_negative_rate": 0.0,
        }
    ])
    comparison_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    
    # Save metadata
    meta = {
        "model_family": "text_baseline",
        "selected_binary_model": best_bin_name,
        "vectorizer": "TfidfVectorizer(ngram=(1,3), max_features=15000, sublinear_tf=True)",
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "test_samples": len(test_df),
        "metrics_val_binary": lr_val_metrics if best_bin_name == "LogisticRegression" else svm_val_metrics,
        "metrics_test_binary": best_test_metrics,
        "metrics_test_multiclass": {
            "macro_f1": round(mc_test_macro_f1, 4),
            "weighted_f1": round(mc_test_weighted_f1, 4)
        },
        "classes": list(mc_model.classes_)
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        
    logger.info("Training and evaluation completed successfully!")

if __name__ == "__main__":
    train_and_evaluate()
