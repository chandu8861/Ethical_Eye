"""
Comprehensive dataset inspection script for Ethical Eye.
Inspects:
- ec_darkpattern / dataset.tsv
- WIPI synthetic dataset
- real-ui dataset
- ContextRico-DP images inventory
"""
import os
import json
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT_DIR / "datasets"
RAW_DIR = DATASETS_DIR / "raw"
REPORTS_DIR = DATASETS_DIR / "reports"

def inspect_tsv():
    print("=" * 60)
    print("1. INSPECTING EC-DARKPATTERN / DATASET.TSV")
    print("=" * 60)
    tsv_path = RAW_DIR / "ec_darkpattern" / "dataset.tsv"
    if not tsv_path.exists():
        print("Missing dataset.tsv")
        return None
    
    df = pd.read_csv(tsv_path, sep="\t")
    print(f"Total rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print(f"Null values:\n{df.isnull().sum()}")
    print(f"Duplicates (text): {df.duplicated(subset=['text']).sum()}")
    print("\nLabel distribution:")
    print(df["label"].value_counts())
    print("\nPattern Category distribution:")
    print(df["Pattern Category"].value_counts())
    print("\nSample rows:")
    for idx, row in df.head(3).iterrows():
        print(f"  [{row['Pattern Category']}] (label={row['label']}): {row['text'][:80]}...")
    return df

def inspect_wipi():
    print("\n" + "=" * 60)
    print("2. INSPECTING WIPI SYNTHETIC DATASET")
    print("=" * 60)
    wipi_path = RAW_DIR / "wipi_synthetic" / "wipi_raw.parquet"
    if not wipi_path.exists():
        print("Missing wipi_raw.parquet")
        return None
    
    df = pd.read_parquet(wipi_path)
    print(f"Total rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    
    # Inspect sample input and output
    print("\nSample row 0:")
    row0 = df.iloc[0]
    print("--- INPUT (first 300 chars) ---")
    print(str(row0["input"])[:300])
    print("--- OUTPUT ---")
    print(str(row0["output"]))
    print("--- FILE_URL ---")
    print(str(row0.get("file_url", "N/A")))
    
    # Let's check sample row 1 and 2
    for i in [1, 5, 10]:
        if i < len(df):
            print(f"\nSample row {i} output: {df.iloc[i]['output']}")
    return df

def inspect_real_ui():
    print("\n" + "=" * 60)
    print("3. INSPECTING REAL-UI DATASET")
    print("=" * 60)
    real_ui_path = RAW_DIR / "real_ui" / "real_ui_metadata.parquet"
    if not real_ui_path.exists():
        print("Missing real_ui_metadata.parquet")
        return None
    
    df = pd.read_parquet(real_ui_path)
    print(f"Total rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print("Split breakdown:")
    print(df["split"].value_counts())
    print(f"Total annotated UI objects across dataset: {df['num_objects'].sum()}")
    print(f"Average objects per image: {df['num_objects'].mean():.2f}")
    sample_objs = df.iloc[0]["objects"]
    print(f"Sample objects schema (truncated): {str(sample_objs)[:200]}")
    return df

def inspect_context_rico():
    print("\n" + "=" * 60)
    print("4. INSPECTING CONTEXTRICO-DP INVENTORY")
    print("=" * 60)
    img_dir = RAW_DIR / "context_rico_dp" / "images"
    mobile_dir = img_dir / "Mobile"
    web_dir = img_dir / "Web"
    
    mobile_count = len(list(mobile_dir.glob("*.jpg"))) if mobile_dir.exists() else 0
    web_count = len(list(web_dir.glob("*.jpg"))) if web_dir.exists() else 0
    print(f"Mobile screenshots found: {mobile_count}")
    print(f"Web screenshots found: {web_count}")
    print(f"Total screenshot inventory: {mobile_count + web_count}")
    
    groundtrue_path = RAW_DIR / "context_rico_dp" / "groundtrue.json"
    if groundtrue_path.exists():
        print(f"groundtrue.json status: Present ({groundtrue_path.stat().st_size} bytes)")
    else:
        print("groundtrue.json status: Not available (Zenodo 403 access restriction logged)")

if __name__ == "__main__":
    inspect_tsv()
    inspect_wipi()
    inspect_real_ui()
    inspect_context_rico()
