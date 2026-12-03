"""
Download and discover datasets for Ethical Eye.
Organizes datasets according to the required directory structure:
datasets/
├── raw/
│   ├── context_rico_dp/
│   ├── ec_darkpattern/
│   ├── wipi_synthetic/
│   ├── real_ui/
│   └── mathur/
├── processed/
├── splits/
├── evaluation/
├── reports/
└── cache/
"""
import os
import shutil
import zipfile
import urllib.request
import json
import logging
from pathlib import Path
from datasets import load_dataset
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT_DIR / "datasets"

RAW_DIR = DATASETS_DIR / "raw"
PROCESSED_DIR = DATASETS_DIR / "processed"
SPLITS_DIR = DATASETS_DIR / "splits"
EVAL_DIR = DATASETS_DIR / "evaluation"
REPORTS_DIR = DATASETS_DIR / "reports"
CACHE_DIR = DATASETS_DIR / "cache"

def setup_directories():
    for d in [
        RAW_DIR / "context_rico_dp",
        RAW_DIR / "context_rico_dp" / "images",
        RAW_DIR / "ec_darkpattern",
        RAW_DIR / "wipi_synthetic",
        RAW_DIR / "real_ui",
        RAW_DIR / "mathur",
        PROCESSED_DIR,
        SPLITS_DIR,
        EVAL_DIR,
        REPORTS_DIR,
        CACHE_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
    logger.info("Created directory structure under %s", DATASETS_DIR)

def process_existing_files():
    # 1. Existing dataset.tsv
    src_tsv = DATASETS_DIR / "dataset.tsv"
    dest_tsv = RAW_DIR / "ec_darkpattern" / "dataset.tsv"
    mathur_tsv = RAW_DIR / "mathur" / "dataset.tsv"
    if src_tsv.exists() and not dest_tsv.exists():
        shutil.copy2(src_tsv, dest_tsv)
        logger.info("Copied dataset.tsv to %s", dest_tsv)
    if dest_tsv.exists() and not mathur_tsv.exists():
        shutil.copy2(dest_tsv, mathur_tsv)
        logger.info("Referenced dataset.tsv in %s (Mathur et al. corpus)", mathur_tsv)

    # 2. Existing ContextRico-DP.zip
    src_zip = DATASETS_DIR / "ContextRico-DP.zip"
    dest_zip = RAW_DIR / "context_rico_dp" / "ContextRico-DP.zip"
    if src_zip.exists() and not dest_zip.exists():
        shutil.copy2(src_zip, dest_zip)
        logger.info("Copied ContextRico-DP.zip to %s", dest_zip)

    # Check already extracted images in datasets/ContextRico-DP/ContextRico-DP
    extracted_source = DATASETS_DIR / "ContextRico-DP" / "ContextRico-DP"
    dest_images = RAW_DIR / "context_rico_dp" / "images"
    
    if extracted_source.exists():
        # Copy or extract images
        for split_folder in ["Mobile", "Web"]:
            src_split = extracted_source / split_folder
            tgt_split = dest_images / split_folder
            if src_split.exists() and not tgt_split.exists():
                shutil.copytree(src_split, tgt_split)
                logger.info("Copied extracted images from %s to %s", src_split, tgt_split)
    elif dest_zip.exists():
        # Unzip into dest_images
        with zipfile.ZipFile(dest_zip, 'r') as zf:
            zf.extractall(RAW_DIR / "context_rico_dp")
            logger.info("Extracted %s", dest_zip)

def download_zenodo_supporting_files():
    """Download groundtrue.json, DPfeatures.xlsx, correction.xlsx from Zenodo record 15036779"""
    files_to_download = [
        ("groundtrue.json", "https://zenodo.org/records/15036779/files/groundtrue.json?download=1"),
        ("DPfeatures.xlsx", "https://zenodo.org/records/15036779/files/DPfeatures.xlsx?download=1"),
        ("correction.xlsx", "https://zenodo.org/records/15036779/files/correction.xlsx?download=1"),
    ]
    target_dir = RAW_DIR / "context_rico_dp"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

    for fname, url in files_to_download:
        dest_path = target_dir / fname
        if dest_path.exists() and dest_path.stat().st_size > 0:
            logger.info("%s already exists (%d bytes)", fname, dest_path.stat().st_size)
            continue
        
        logger.info("Downloading %s from %s...", fname, url)
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                content = resp.read()
                with open(dest_path, "wb") as f:
                    f.write(content)
            logger.info("Successfully downloaded %s (%d bytes)", fname, len(content))
        except Exception as e:
            logger.warning("Could not download %s directly from Zenodo: %s", fname, e)
            # Try alternate URL pattern
            alt_url = f"https://zenodo.org/api/records/15036779/files-archive"
            logger.info("Attempted download failed for %s. Error logged.", fname)

def download_wipi():
    """Load WIPI/deceptive_patterns_synthetic and save raw records to parquet"""
    dest_path = RAW_DIR / "wipi_synthetic" / "wipi_raw.parquet"
    if dest_path.exists():
        logger.info("WIPI raw parquet already exists at %s", dest_path)
        return

    logger.info("Loading WIPI/deceptive_patterns_synthetic...")
    try:
        ds = load_dataset("WIPI/deceptive_patterns_synthetic")
        train_df = ds["train"].to_pandas()
        test_df = ds["test"].to_pandas() if "test" in ds else pd.DataFrame()
        
        combined_df = pd.concat([train_df, test_df], ignore_index=True)
        combined_df.to_parquet(dest_path, index=False)
        logger.info("Saved %d WIPI raw records to %s", len(combined_df), dest_path)
    except Exception as e:
        logger.error("Failed to load WIPI: %s", e)

def download_real_ui():
    """Load egnch/real-ui and save annotations/metadata to parquet"""
    dest_path = RAW_DIR / "real_ui" / "real_ui_metadata.parquet"
    if dest_path.exists():
        logger.info("real_ui raw parquet already exists at %s", dest_path)
        return

    logger.info("Loading egnch/real-ui...")
    try:
        ds = load_dataset("egnch/real-ui")
        records = []
        for split_name in ds.keys():
            split_ds = ds[split_name]
            for idx, item in enumerate(split_ds):
                # Save metadata and object annotations
                objs = item.get("objects", {})
                records.append({
                    "split": split_name,
                    "sample_idx": idx,
                    "objects": json.dumps(objs) if isinstance(objs, dict) else str(objs),
                    "num_objects": len(objs.get("category", [])) if isinstance(objs, dict) else 0,
                    "image_size": f"{item['image'].size}" if hasattr(item.get("image"), "size") else "unknown"
                })
        df = pd.DataFrame(records)
        df.to_parquet(dest_path, index=False)
        logger.info("Saved %d real_ui records to %s", len(df), dest_path)
    except Exception as e:
        logger.error("Failed to load real-ui: %s", e)

if __name__ == "__main__":
    setup_directories()
    process_existing_files()
    download_zenodo_supporting_files()
    download_wipi()
    download_real_ui()
    logger.info("Dataset discovery and download completed.")
