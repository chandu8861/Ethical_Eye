"""
Leakage-resistant Group Splitter for Ethical Eye.
Splits data by domain/website group into:
- datasets/splits/train.parquet
- datasets/splits/validation.parquet
- datasets/splits/test.parquet
Ensures zero data leakage between splits.
"""
import logging
from pathlib import Path
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "datasets" / "processed"
SPLITS_DIR = ROOT_DIR / "datasets" / "splits"

def build_splits(test_ratio=0.15, val_ratio=0.15, random_seed=42):
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    text_path = PROCESSED_DIR / "text_samples.parquet"
    if not text_path.exists():
        raise FileNotFoundError(f"Missing {text_path}. Run prepare_datasets.py first.")
        
    df = pd.read_parquet(text_path)
    logger.info("Loaded %d text samples for splitting", len(df))
    
    # Unique domains/website groups
    domains = df["domain"].unique()
    np.random.seed(random_seed)
    np.random.shuffle(domains)
    
    n_total = len(domains)
    n_test = int(n_total * test_ratio)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_test - n_val
    
    test_domains = set(domains[:n_test])
    val_domains = set(domains[n_test:n_test + n_val])
    train_domains = set(domains[n_test + n_val:])
    
    df_train = df[df["domain"].isin(train_domains)].copy()
    df_val = df[df["domain"].isin(val_domains)].copy()
    df_test = df[df["domain"].isin(test_domains)].copy()
    
    logger.info("Train set: %d samples across %d domains", len(df_train), len(train_domains))
    logger.info("Validation set: %d samples across %d domains", len(df_val), len(val_domains))
    logger.info("Test set: %d samples across %d domains", len(df_test), len(test_domains))
    
    # Verify zero leakage
    train_set = set(df_train["domain"])
    val_set = set(df_val["domain"])
    test_set = set(df_test["domain"])
    assert len(train_set.intersection(val_set)) == 0, "Leakage detected between train and val!"
    assert len(train_set.intersection(test_set)) == 0, "Leakage detected between train and test!"
    assert len(val_set.intersection(test_set)) == 0, "Leakage detected between val and test!"
    logger.info("Verified: Zero domain overlap between splits!")
    
    train_path = SPLITS_DIR / "train.parquet"
    val_path = SPLITS_DIR / "validation.parquet"
    test_path = SPLITS_DIR / "test.parquet"
    
    df_train.to_parquet(train_path, index=False)
    df_val.to_parquet(val_path, index=False)
    df_test.to_parquet(test_path, index=False)
    
    logger.info("Successfully exported splits to %s", SPLITS_DIR)

if __name__ == "__main__":
    build_splits()
