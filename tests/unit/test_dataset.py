"""
Unit tests for Ethical Eye dataset processing, schema validation, and split integrity.
"""
import pytest
import pandas as pd
from pathlib import Path
from ml.prepare_datasets import normalize_label, TAXONOMY_MAP
from ml.build_splits import build_splits

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = ROOT_DIR / "datasets" / "processed"
SPLITS_DIR = ROOT_DIR / "datasets" / "splits"

def test_label_normalization():
    assert normalize_label("Urgency") == "false_urgency"
    assert normalize_label("Scarcity") == "false_scarcity"
    assert normalize_label("Social Proof") == "social_proof"
    assert normalize_label("Sneaking") == "sneaking_and_hidden_costs"
    assert normalize_label("Forced Action") == "forced_action"
    assert normalize_label("Not Dark Pattern") == "non_deceptive"
    assert normalize_label("confirmshaming") == "confirmshaming"
    assert normalize_label("interface-interference") == "interface_interference"
    assert normalize_label("unknown_nonsense_pattern") == "other"

def test_processed_text_samples_schema():
    text_path = PROCESSED_DIR / "text_samples.parquet"
    assert text_path.exists(), "Processed text_samples.parquet must exist"
    df = pd.read_parquet(text_path)
    required_cols = {"source", "domain", "text", "category", "is_deceptive"}
    assert required_cols.issubset(df.columns), f"Missing columns in text_samples: {required_cols - set(df.columns)}"
    assert len(df) > 1000, "Should have over 1000 cleaned text samples"
    assert df["is_deceptive"].isin([0, 1]).all(), "Binary labels must be 0 or 1"
    assert not df["text"].isnull().any(), "No null text allowed"

def test_processed_ui_elements_schema():
    ui_path = PROCESSED_DIR / "ui_elements.parquet"
    assert ui_path.exists(), "Processed ui_elements.parquet must exist"
    df = pd.read_parquet(ui_path)
    required_cols = {"source", "domain", "text", "element_type", "width", "height", "font_size", "category", "is_deceptive"}
    assert required_cols.issubset(df.columns), f"Missing columns in ui_elements: {required_cols - set(df.columns)}"
    assert len(df) > 10000, "Should have parsed UI elements"

def test_splits_integrity_and_zero_leakage():
    train_path = SPLITS_DIR / "train.parquet"
    val_path = SPLITS_DIR / "validation.parquet"
    test_path = SPLITS_DIR / "test.parquet"
    
    assert train_path.exists() and val_path.exists() and test_path.exists()
    
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    test_df = pd.read_parquet(test_path)
    
    train_doms = set(train_df["domain"])
    val_doms = set(val_df["domain"])
    test_doms = set(test_df["domain"])
    
    # Strictly zero leakage between splits
    assert len(train_doms.intersection(val_doms)) == 0, "Train-Val domain leakage detected!"
    assert len(train_doms.intersection(test_doms)) == 0, "Train-Test domain leakage detected!"
    assert len(val_doms.intersection(test_doms)) == 0, "Val-Test domain leakage detected!"
