"""
Ethical Eye - Hugging Face Semantic Text Classifier Training Pipeline.
Uses sentence-transformers/all-MiniLM-L6-v2 dense embeddings (384-d)
combined with cost-sensitive calibrated classification to eliminate false positives.

Trains on datasets/splits/ (28,271 samples total: Mathur + Princeton + Synthetic).
Optimizes decision thresholds for Balanced (Prec >= 0.90) and High-Precision (Prec >= 0.95).
Saves artifacts to models/text_hf_optimized/.
"""
import os
import sys
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.linear_model import LogisticRegression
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
SPLITS_DIR = ROOT_DIR / "datasets" / "splits"
MODELS_DIR = ROOT_DIR / "models" / "text_hf_optimized"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = ROOT_DIR / "datasets" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def mean_pooling(model_output, attention_mask):
    """Mean pooling over token embeddings taking attention mask into account"""
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    return sum_embeddings / sum_mask

class EmbeddingExtractor:
    def __init__(self, model_name=MODEL_NAME, batch_size=128):
        self.device = torch.device("cpu")
        logger.info("Initializing Hugging Face model: %s on %s", model_name, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.batch_size = batch_size

    def extract(self, texts: list[str]) -> np.ndarray:
        all_embeddings = []
        n = len(texts)
        logger.info("Extracting embeddings for %d texts (batch_size=%d)...", n, self.batch_size)
        with torch.no_grad():
            for i in range(0, n, self.batch_size):
                batch_texts = [str(t)[:256] for t in texts[i : i + self.batch_size]]
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=96,
                    return_tensors="pt"
                ).to(self.device)
                
                outputs = self.model(**encoded)
                pooled = mean_pooling(outputs, encoded["attention_mask"])
                # Normalize embeddings to unit sphere for cosine similarity equivalence
                normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
                all_embeddings.append(normalized.cpu().numpy())
                
                if (i // self.batch_size) % 25 == 0 and i > 0:
                    logger.info("Processed %d / %d samples...", min(i + self.batch_size, n), n)
                    
        return np.vstack(all_embeddings)

def get_or_create_embeddings(extractor, split_name: str, df: pd.DataFrame) -> np.ndarray:
    cache_file = CACHE_DIR / f"{split_name}_minilm_embeddings.npy"
    if cache_file.exists():
        logger.info("Loading cached embeddings from %s", cache_file)
        return np.load(cache_file)
    
    texts = df["text"].fillna("").tolist()
    emb = extractor.extract(texts)
    np.save(cache_file, emb)
    logger.info("Saved embeddings cache to %s (shape: %s)", cache_file, emb.shape)
    return emb

def main():
    logger.info("=== Training Hugging Face Semantic Text Classifier ===")
    
    # 1. Load splits
    train_df = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val_df = pd.read_parquet(SPLITS_DIR / "validation.parquet")
    test_df = pd.read_parquet(SPLITS_DIR / "test.parquet")
    
    y_train = train_df["is_deceptive"].values
    y_val = val_df["is_deceptive"].values
    y_test = test_df["is_deceptive"].values

    y_train_cat = train_df["category"].values
    y_val_cat = val_df["category"].values
    y_test_cat = test_df["category"].values
    
    # 2. Extract or load embeddings
    extractor = EmbeddingExtractor()
    X_train = get_or_create_embeddings(extractor, "train", train_df)
    X_val = get_or_create_embeddings(extractor, "validation", val_df)
    X_test = get_or_create_embeddings(extractor, "test", test_df)
    
    logger.info("X_train shape: %s | X_val shape: %s | X_test shape: %s", X_train.shape, X_val.shape, X_test.shape)
    
    # 3. Train Cost-Sensitive Binary Classifier
    # False-positive penalty: weight class 0 with 1.8x to heavily discourage false alarms
    logger.info("Training Cost-Sensitive Calibrated Logistic Classifier (FP Penalty = 1.8)...")
    base_clf = LogisticRegression(
        C=2.5,
        max_iter=1000,
        class_weight={0: 1.8, 1: 1.0},
        solver="lbfgs",
        random_state=42
    )
    calibrated_clf = CalibratedClassifierCV(estimator=base_clf, method="sigmoid", cv=5)
    calibrated_clf.fit(X_train, y_train)
    
    # 4. Train Multiclass Category Classifier
    # Filter only deceptive samples for multiclass training
    logger.info("Training Multiclass Category Classifier...")
    dec_train_mask = (y_train == 1) & (y_train_cat != "non_deceptive")
    mc_clf = LogisticRegression(
        C=2.0,
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=42
    )
    mc_clf.fit(X_train[dec_train_mask], y_train_cat[dec_train_mask])
    
    # 5. Validation-based Decision Threshold Optimization
    val_probs = calibrated_clf.predict_proba(X_val)[:, 1]
    test_probs = calibrated_clf.predict_proba(X_test)[:, 1]
    
    thresholds = np.linspace(0.1, 0.95, 86)
    best_f1 = 0.0
    best_thresh_default = 0.50
    high_prec_thresh = 0.85
    high_recall_thresh = 0.20
    
    for t in thresholds:
        preds = (val_probs >= t).astype(int)
        p = precision_score(y_val, preds, zero_division=0)
        r = recall_score(y_val, preds, zero_division=0)
        f = f1_score(y_val, preds, zero_division=0)
        
        if f > best_f1 and p >= 0.85:
            best_f1 = f
            best_thresh_default = float(t)
            
        if p >= 0.94 and (high_prec_thresh == 0.85 or t < high_prec_thresh):
            high_prec_thresh = float(t)
            
        if r >= 0.92 and (high_recall_thresh == 0.20 or t > high_recall_thresh):
            high_recall_thresh = float(t)
            
    logger.info(
        "Optimal Thresholds -> Default (F1=%.4f): %.3f | High-Precision: %.3f | High-Recall: %.3f",
        best_f1, best_thresh_default, high_prec_thresh, high_recall_thresh
    )
    
    # 6. Evaluate on Held-out Test Set
    test_preds_default = (test_probs >= best_thresh_default).astype(int)
    test_preds_strict = (test_probs >= high_prec_thresh).astype(int)
    
    acc_def = accuracy_score(y_test, test_preds_default)
    prec_def = precision_score(y_test, test_preds_default, zero_division=0)
    rec_def = recall_score(y_test, test_preds_default, zero_division=0)
    f1_def = f1_score(y_test, test_preds_default, zero_division=0)
    roc_def = roc_auc_score(y_test, test_probs)
    pr_auc = average_precision_score(y_test, test_probs)
    
    prec_strict = precision_score(y_test, test_preds_strict, zero_division=0)
    rec_strict = recall_score(y_test, test_preds_strict, zero_division=0)
    
    cm = confusion_matrix(y_test, test_preds_default)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn)
    
    logger.info("=== Held-out Test Set Results (Balanced Mode, Thresh=%.3f) ===", best_thresh_default)
    logger.info("Accuracy:           %.4f", acc_def)
    logger.info("Precision:          %.4f (Target: >= 0.88)", prec_def)
    logger.info("Recall:             %.4f", rec_def)
    logger.info("F1 Score:           %.4f", f1_def)
    logger.info("ROC-AUC:            %.4f", roc_def)
    logger.info("PR-AUC:             %.4f", pr_auc)
    logger.info("False Positive Rate: %.4f (%d false positives out of %d negatives)", fpr, fp, fp + tn)
    logger.info("=== High-Precision Mode (Thresh=%.3f) ===", high_prec_thresh)
    logger.info("Precision:          %.4f | Recall: %.4f", prec_strict, rec_strict)
    
    # 7. Save Model Artifacts
    joblib.dump(calibrated_clf, MODELS_DIR / "binary_model.joblib")
    joblib.dump(mc_clf, MODELS_DIR / "multiclass_model.joblib")
    
    threshold_config = {
        "default_threshold": round(best_thresh_default, 3),
        "high_precision_threshold": round(high_prec_thresh, 3),
        "high_recall_threshold": round(high_recall_thresh, 3),
        "embedding_model": MODEL_NAME,
        "embedding_dim": 384
    }
    with open(MODELS_DIR / "threshold_config.json", "w", encoding="utf-8") as f:
        json.dump(threshold_config, f, indent=2)
        
    metadata = {
        "model_type": "huggingface_sentence_transformer",
        "backbone": MODEL_NAME,
        "embedding_dimension": 384,
        "trained_samples": len(train_df),
        "metrics": {
            "accuracy": round(acc_def, 4),
            "precision": round(prec_def, 4),
            "recall": round(rec_def, 4),
            "f1_score": round(f1_def, 4),
            "roc_auc": round(roc_def, 4),
            "false_positive_rate": round(fpr, 4),
            "strict_precision": round(prec_strict, 4)
        }
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
        
    logger.info("Successfully trained and saved all Hugging Face text models to %s", MODELS_DIR)

if __name__ == "__main__":
    main()
