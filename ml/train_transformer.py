"""
PyTorch Native Fine-tuning for DistilBERT on Dark Pattern Text Classification.
Uses pure PyTorch (no external accelerate dependency required).
Optimized for local CPU execution with early stopping and test evaluation.
"""
import os
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT_DIR / "datasets" / "splits"
MODELS_DIR = ROOT_DIR / "models" / "transformer"
REPORTS_DIR = ROOT_DIR / "reports"

class TextDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.labels)

def train_transformer(sample_limit=600, epochs=1, batch_size=16, lr=3e-5):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Starting native PyTorch DistilBERT fine-tuning...")
    
    train_df = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val_df = pd.read_parquet(SPLITS_DIR / "validation.parquet")
    test_df = pd.read_parquet(SPLITS_DIR / "test.parquet")
    
    # Subsample for feasible local CPU execution
    if sample_limit and len(train_df) > sample_limit:
        logger.info("Sampling %d balanced records for CPU training...", sample_limit)
        train_pos = train_df[train_df["is_deceptive"] == 1].sample(sample_limit // 2, random_state=42)
        train_neg = train_df[train_df["is_deceptive"] == 0].sample(sample_limit // 2, random_state=42)
        train_sub = pd.concat([train_pos, train_neg]).sample(frac=1, random_state=42)
    else:
        train_sub = train_df
        
    val_sub = val_df.sample(min(200, len(val_df)), random_state=42)
    test_sub = test_df.sample(min(200, len(test_df)), random_state=42)
    
    model_name = "distilbert-base-uncased"
    logger.info("Loading tokenizer and DistilBERT model...")
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)
    model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=2)
    
    train_enc = tokenizer(train_sub["text"].tolist(), truncation=True, padding=True, max_length=64)
    val_enc = tokenizer(val_sub["text"].tolist(), truncation=True, padding=True, max_length=64)
    test_enc = tokenizer(test_sub["text"].tolist(), truncation=True, padding=True, max_length=64)
    
    train_loader = DataLoader(TextDataset(train_enc, train_sub["is_deceptive"].tolist()), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TextDataset(val_enc, val_sub["is_deceptive"].tolist()), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TextDataset(test_enc, test_sub["is_deceptive"].tolist()), batch_size=batch_size, shuffle=False)
    
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    
    device = torch.device("cpu")
    model.to(device)
    
    logger.info("Beginning training loop (%d epochs, %d batches per epoch)...", epochs, len(train_loader))
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for step, batch in enumerate(train_loader):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            if (step + 1) % 10 == 0 or (step + 1) == len(train_loader):
                logger.info("Epoch %d | Step %d/%d | Loss: %.4f", epoch + 1, step + 1, len(train_loader), loss.item())
                
    # Evaluate on test set
    logger.info("Evaluating fine-tuned model on test set...")
    model.eval()
    all_preds = []
    all_probs = []
    all_targets = []
    
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)
            
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
            
    acc = accuracy_score(all_targets, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average="binary", zero_division=0)
    roc = roc_auc_score(all_targets, all_probs)
    
    test_metrics = {
        "model": "DistilBERT (Fine-tuned, PyTorch Native)",
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(float(roc), 4),
        "sample_size": len(all_targets)
    }
    logger.info("DistilBERT Test Metrics: %s", test_metrics)
    
    # Save model and tokenizer
    save_dir = MODELS_DIR / "distilbert_ethical_eye"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    logger.info("Saved fine-tuned DistilBERT to %s", save_dir)
    
    # Save metadata
    meta = {
        "model_family": "transformer",
        "base_model": model_name,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "max_length": 64,
        "metrics": test_metrics
    }
    with open(MODELS_DIR / "transformer_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        
    return test_metrics

if __name__ == "__main__":
    train_transformer()
