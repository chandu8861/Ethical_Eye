"""
Ethical Eye - Phase 6 Multimodal Human Review Interface / CLI.
Allows human reviewers to:
1. Inspect multimodal samples (screenshot, text, DOM context, proposed category).
2. Verify or correct ground-truth labels.
3. Add reviewer notes and update reviewer_status from 'pending_review' to 'verified' or 'rejected'.
4. Ensure no unreviewed AI predictions act as ground-truth.
"""
import os
import sys
import argparse
import logging
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
EVAL_CSV = ROOT_DIR / "datasets" / "evaluation" / "multimodal_review.csv"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def list_samples(status_filter=None):
    if not EVAL_CSV.exists():
        print(f"Error: {EVAL_CSV} not found.")
        return
    df = pd.read_csv(EVAL_CSV)
    if status_filter:
        df = df[df["reviewer_status"] == status_filter]
    print(f"\n--- Multimodal Evaluation Dataset ({len(df)} samples) ---")
    for idx, row in df.iterrows():
        print(f"[{row['sample_id']}] Status: {row['reviewer_status']:<14} | Provenance: {row['annotation_provenance']:<24} | Category: {row['ground_truth_category']:<26} | Text: {str(row['relevant_text'])[:60]}...")

def inspect_sample(sample_id):
    if not EVAL_CSV.exists():
        print(f"Error: {EVAL_CSV} not found.")
        return
    df = pd.read_csv(EVAL_CSV)
    matches = df[df["sample_id"] == sample_id]
    if len(matches) == 0:
        print(f"Sample {sample_id} not found.")
        return
    row = matches.iloc[0]
    print(f"\n================ Sample: {row['sample_id']} ================")
    print(f"Dataset Source:         {row['dataset_source']}")
    print(f"Group/Website:          {row['group_or_website_id']}")
    print(f"Screenshot Path:        {row['screenshot_path']}")
    print(f"Relevant Text:          {row['relevant_text']}")
    print(f"DOM Context:            {row['dom_context']}")
    print(f"Ground Truth Category:  {row['ground_truth_category']}")
    print(f"Binary Ground Truth:    {row['binary_ground_truth']}")
    print(f"Evidence Description:   {row['evidence_description']}")
    print(f"Bounding Box:           {row['bounding_box']}")
    print(f"Provenance:             {row['annotation_provenance']}")
    print(f"Reviewer Status:        {row['reviewer_status']}")
    print(f"Reviewer Notes:         {row['reviewer_notes']}")
    print("========================================================\n")

def review_sample(sample_id, new_status, new_category=None, notes=None):
    if not EVAL_CSV.exists():
        print(f"Error: {EVAL_CSV} not found.")
        return
    df = pd.read_csv(EVAL_CSV)
    mask = df["sample_id"] == sample_id
    if not mask.any():
        print(f"Sample {sample_id} not found.")
        return
    df.loc[mask, "reviewer_status"] = new_status
    if new_category:
        df.loc[mask, "ground_truth_category"] = new_category
        df.loc[mask, "binary_ground_truth"] = 0 if new_category == "non_deceptive" else 1
    if notes:
        df.loc[mask, "reviewer_notes"] = notes
    df.loc[mask, "annotation_provenance"] = "human_verified"
    df.to_csv(EVAL_CSV, index=False)
    print(f"Successfully updated {sample_id} -> Status: {new_status}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ethical Eye Multimodal Annotation Review Workflow")
    parser.add_argument("--list", action="store_true", help="List all evaluation samples")
    parser.add_argument("--filter", type=str, help="Filter by reviewer_status (verified, pending_review, rejected)")
    parser.add_argument("--inspect", type=str, help="Inspect detailed information for a sample ID")
    parser.add_argument("--update", type=str, help="Sample ID to update")
    parser.add_argument("--status", type=str, choices=["verified", "pending_review", "rejected"], help="New status")
    parser.add_argument("--category", type=str, help="Corrected category")
    parser.add_argument("--notes", type=str, help="Reviewer notes")
    args = parser.parse_args()

    if args.list:
        list_samples(args.filter)
    elif args.inspect:
        inspect_sample(args.inspect)
    elif args.update and args.status:
        review_sample(args.update, args.status, args.category, args.notes)
    else:
        list_samples()
