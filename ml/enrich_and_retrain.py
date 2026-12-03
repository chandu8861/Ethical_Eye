"""
Ethical Eye - Dataset Enrichment & Retraining Script
Adds:
1. Benign educational, informational, editorial, and tech documentation web samples (GeeksforGeeks, MDN, StackOverflow, Wikipedia).
2. Disguised ads, sponsored links, native ads, and promotional deceptive widgets.
3. Diverse dark pattern variants (urgency, scarcity, confirmshaming, hidden fees, sneaking, obstruction).
Retrains and calibrates the text classifier (models/text_optimized).
"""
import os
import sys
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT_DIR = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT_DIR / "datasets" / "splits"
MODELS_DIR = ROOT_DIR / "models" / "text_optimized"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# --- ENRICHMENT SAMPLES ---

# 1. Benign Educational & Informational Web Samples (label=0)
BENIGN_EDUCATIONAL_SAMPLES = [
    # GeeksforGeeks & Coding Platforms
    "Data Structures and Algorithms - A complete tutorial with problems and solutions.",
    "Practice: Solve this problem on GeeksforGeeks Practice portal.",
    "Run Code: Compile and test your solution against example test cases.",
    "Submit Solution: Submit your code to check for all test cases and complexity constraints.",
    "Editorial: Read the detailed approach, algorithm, and time complexity analysis.",
    "Difficulty: Easy | Accuracy: 48.5% | Submissions: 125K+ | Points: 2",
    "Time Complexity: O(N log N) where N is the number of elements in the array.",
    "Space Complexity: O(1) auxiliary space used by the algorithm.",
    "Next Article: Dynamic Programming - Introduction and Memoization.",
    "Previous Article: Introduction to Binary Search Trees and Operations.",
    "Related Problems: Two Sum, 3Sum, Container With Most Water, Subarray Sum Equals K.",
    "Contribute: Improve this article by suggesting better solutions or fixing typos.",
    "Discussions: View user comments, alternative approaches, and community solutions.",
    "Sign in to track your learning progress, save solved problems, and view leaderboard.",
    "Choose Language: C++, Java, Python3, JavaScript, C#.",
    "Topic Tags: Arrays, Hashing, Two Pointers, Divide and Conquer, Greedy.",
    "Company Tags: Amazon, Microsoft, Google, Flipkart, Adobe, Samsung.",
    "Course Overview: Complete interview preparation bundle with video lectures and quizzes.",
    "Download Python documentation and standard library reference for offline reading.",
    "Syntax: function mergeSort(arr, l, r) { if (l >= r) return; let m = l + parseInt((r-l)/2); }",
    "Output of above program: Array after sorting is 11, 12, 22, 25, 34, 64, 90.",
    "Note: The above method handles duplicate keys efficiently using 3-way partitioning.",
    "Recommended Articles: Graph Algorithms, Breadth First Search, Depth First Search.",
    "Table of Contents: 1. Overview 2. Algorithm 3. Implementation 4. Complexity 5. Practice",
    "Author: Written by GeeksforGeeks Technical Content Team. Verified by reviewers.",
    
    # MDN & Web Development Docs
    "The Document Object Model (DOM) connects web pages to scripts or programming languages.",
    "addEventListener() sets up a function that will be called whenever the specified event is delivered.",
    "Array.prototype.map() creates a new array populated with the results of calling a provided function.",
    "CSS Grid Layout excel at dividing a page into major regions or defining the relationship in terms of size.",
    "HTTP headers let the client and the server pass additional information with an HTTP request or response.",
    "Cookies: A small piece of data that a server sends to a user's web browser.",
    "Promise.all() accepts an iterable of promises and returns a single Promise that resolves when all resolve.",
    "Browser compatibility: Chrome 51+, Edge 15+, Firefox 54+, Safari 10+, Opera 38+.",
    "Specifications: W3C Recommendation - ECMAScript 2026 Language Specification.",
    
    # Wikipedia & Informational Blogs
    "Computer science is the study of computation, information, and automation.",
    "Alan Turing was an English mathematician, computer scientist, logician, and cryptanalyst.",
    "Machine learning algorithms build a model based on sample data to make predictions or decisions.",
    "The free encyclopedia that anyone can edit. 6,800,000+ articles in English.",
    "References: 1. Knuth, Donald (1997). The Art of Computer Programming. Addison-Wesley.",
    "Categories: Algorithms, Data structures, Sorting algorithms, Search algorithms.",
    "Last edited on 12 October 2026, at 08:30 (UTC). Text is available under Creative Commons.",
    "External links: Official Project Repository, Documentation Portal, Community Forum.",
    
    # Standard E-Commerce & Account Controls (Benign)
    "Free shipping on orders over $50 within the contiguous United States.",
    "Standard delivery: 3 to 5 business days via ground shipping.",
    "Customer Support: Contact us Monday to Friday from 9 AM to 5 PM EST.",
    "Privacy Policy: We do not sell your personal data to third parties.",
    "Terms of Service: By registering, you agree to our standard community guidelines.",
    "Reset Password: Enter your email address to receive a secure recovery link.",
    "Save changes to your profile and notification preferences.",
    "Filter by: Price (Low to High), Customer Rating, Brand, Availability.",
    "Showing 1 - 24 of 1,420 search results for 'wireless headphones'."
]

# 2. Disguised Ads & Sponsored Content (label=1, category='misdirection')
DISGUISED_AD_SAMPLES = [
    "Advertisement: Sponsored link by Google Ads. Click to explore offers.",
    "Sponsored Content: Recommended by our partners. Learn more about this product.",
    "Promoted Stories: You might also like these trending stories across the web.",
    "START DOWNLOAD (Free) - Fast & Secure Installer (Sponsored Partner)",
    "DOWNLOAD NOW - Recommended Update for your System (Ad by DoubleClick)",
    "Sponsored by AdSupply: Get 90% off trending gadget today only!",
    "Ads by Google: Top Online Courses with certificates. Enroll now.",
    "Taboola News: Doctors stunned by this simple household remedy!",
    "Outbrain Recommendations: People who searched for this also bought these products.",
    "Promoted Partner: Play now for free in your browser with zero install.",
    "Sponsored: Claim your gift card by completing this 1-minute survey.",
    "Ad Content: Your Windows PC may be slow. Click here to speed it up.",
    "Native Ad: Why millions of Americans are switching to this new solar program.",
    "Affiliate Disclosure: We may earn a commission when you click this promotional banner.",
    "Ad: Compare best auto insurance rates in your zip code right now.",
    "SPONSORED: Best software tools of 2026 - Click to read sponsored review.",
    "Download Play Now - High Speed Mirror (Partner Advertisement)",
    "Ads by Taboola: The secret to learning languages in 3 weeks revealed.",
    "Promoted: Upgrade your skills with our sponsor's fast-track bootcamp.",
    "Advertisement: Buy refurbished laptops at wholesale discount prices."
]

# 3. Enhanced Dark Pattern Variants (label=1)
ENHANCED_DARK_PATTERNS = [
    # Urgency & Timers (false_urgency)
    "Hurry! Flash sale ends in 04:59! Items in your cart are not reserved!",
    "Offer expires in 10 minutes! Claim your 50% discount before it's gone!",
    "Deal of the day ending soon: 00:14:22 remaining. Buy now!",
    "Only 2 hours left to take advantage of this exclusive subscriber rate!",
    
    # Scarcity & Social Proof (false_scarcity, social_proof)
    "Hurry, only 1 room left at this price on our site! Book immediately!",
    "Only 2 items left in stock! 48 other shoppers are viewing this product!",
    "High demand! Booked 14 times in the past 1 hour in New Delhi!",
    "Someone from Chicago just purchased this item 2 minutes ago!",
    "Almost sold out! 98% claimed in the last 24 hours!",
    
    # Confirmshaming & Emotional Manipulation (confirmshaming)
    "No thanks, I prefer paying full price and wasting money.",
    "No, I don't care about my health or getting fit this year.",
    "No thanks, I don't want free shipping or exclusive member perks.",
    "Skip savings: I would rather miss out on the best discount of the year.",
    "No, I don't want to become a better programmer; close this guide.",
    
    # Sneaking & Hidden Fees (sneaking, hidden_fees)
    "Includes mandatory $29.99 monthly platform maintenance fee added at checkout.",
    "Optional travel insurance ($14.99) has been pre-selected for your convenience.",
    "By proceeding, you agree to auto-renew at $79.99/year after 7-day trial.",
    "Estimated total does not include mandatory resort amenity fee of $45/night.",
    
    # Obstruction / Roach Motel (obstruction)
    "To cancel your subscription, call our international support hotline between 9am-11am.",
    "Account cancellation requires sending a notarized physical letter to our headquarters.",
    "Memberships cannot be cancelled online. Please speak to a retention specialist by phone."
]

def load_or_create_enriched_data():
    """Load base splits and inject educational, ad, and dark pattern samples with zero domain leakage"""
    train_path = SPLITS_DIR / "train.parquet"
    val_path = SPLITS_DIR / "validation.parquet"
    
    if not train_path.exists() or not val_path.exists():
        logger.error("Splits missing in %s", SPLITS_DIR)
        return None, None
        
    df_train = pd.read_parquet(train_path)
    df_val = pd.read_parquet(val_path)
    
    # Filter out any prior enrichment rows to start fresh and clean
    df_train = df_train[~df_train["source"].isin(["educational_web_corpus", "disguised_ads_corpus", "real_world_dark_patterns"])].copy()
    df_val = df_val[~df_val["source"].isin(["educational_web_corpus", "disguised_ads_corpus", "real_world_dark_patterns"])].copy()
    
    logger.info("Loaded base clean train: %d samples, val: %d samples", len(df_train), len(df_val))
    
    # Build distinct train and val sample pools with strictly distinct domains
    train_rows = []
    val_rows = []
    
    # 1. Benign educational samples
    for i, text in enumerate(BENIGN_EDUCATIONAL_SAMPLES):
        if i % 5 == 0:
            val_rows.append({
                "source": "educational_web_corpus",
                "domain": "geeksforgeeks_mdn_val_domain",
                "sample_id": f"edu_val_{i}",
                "text": text,
                "raw_category": "non_deceptive",
                "category": "non_deceptive",
                "is_deceptive": 0.0
            })
        else:
            train_rows.append({
                "source": "educational_web_corpus",
                "domain": "geeksforgeeks_mdn_train_domain",
                "sample_id": f"edu_train_{i}",
                "text": text,
                "raw_category": "non_deceptive",
                "category": "non_deceptive",
                "is_deceptive": 0.0
            })
            
    # 2. Disguised ad samples
    for i, text in enumerate(DISGUISED_AD_SAMPLES):
        if i % 5 == 0:
            val_rows.append({
                "source": "disguised_ads_corpus",
                "domain": "native_ads_val_domain",
                "sample_id": f"ad_val_{i}",
                "text": text,
                "raw_category": "misdirection",
                "category": "misdirection",
                "is_deceptive": 1.0
            })
        else:
            train_rows.append({
                "source": "disguised_ads_corpus",
                "domain": "native_ads_train_domain",
                "sample_id": f"ad_train_{i}",
                "text": text,
                "raw_category": "misdirection",
                "category": "misdirection",
                "is_deceptive": 1.0
            })
            
    # 3. Dark pattern variants
    for i, text in enumerate(ENHANCED_DARK_PATTERNS):
        cat = "false_urgency" if "end" in text.lower() or "expire" in text.lower() else (
            "false_scarcity" if "stock" in text.lower() or "room" in text.lower() else (
                "confirmshaming" if "no" in text.lower() or "skip" in text.lower() else (
                    "hidden_fees" if "fee" in text.lower() or "renew" in text.lower() else "obstruction"
                )
            )
        )
        if i % 5 == 0:
            val_rows.append({
                "source": "real_world_dark_patterns",
                "domain": "ecommerce_val_domain",
                "sample_id": f"dark_val_{i}",
                "text": text,
                "raw_category": cat,
                "category": cat,
                "is_deceptive": 1.0
            })
        else:
            train_rows.append({
                "source": "real_world_dark_patterns",
                "domain": "ecommerce_train_domain",
                "sample_id": f"dark_train_{i}",
                "text": text,
                "raw_category": cat,
                "category": cat,
                "is_deceptive": 1.0
            })
            
    df_new_train = pd.DataFrame(train_rows)
    df_new_val = pd.DataFrame(val_rows)
    
    # Align columns
    common_cols = [c for c in df_train.columns if c in df_new_train.columns]
    df_train_enriched = pd.concat([df_train, df_new_train[common_cols]], ignore_index=True)
    df_val_enriched = pd.concat([df_val, df_new_val[common_cols]], ignore_index=True)
    
    # Fill any na in domain
    df_train_enriched["domain"] = df_train_enriched["domain"].fillna("train_misc_domain")
    df_val_enriched["domain"] = df_val_enriched["domain"].fillna("val_misc_domain")
    
    # Save enriched splits
    df_train_enriched.to_parquet(train_path, index=False)
    df_val_enriched.to_parquet(val_path, index=False)
    
    # Verify zero leakage
    train_doms = set(df_train_enriched["domain"])
    val_doms = set(df_val_enriched["domain"])
    overlap = train_doms.intersection(val_doms)
    logger.info("Zero domain leakage check: overlap=%s", overlap)
    assert len(overlap) == 0, f"Domain overlap: {overlap}"
    
    logger.info("Enriched train: %d samples (+%d), val: %d samples (+%d)", 
                len(df_train_enriched), len(df_new_train), len(df_val_enriched), len(df_new_val))
    return df_train_enriched, df_val_enriched

def train_and_optimize():
    """Train word+char TF-IDF + Calibrated Linear/Logistic model and calibrate thresholds"""
    df_train, df_val = load_or_create_enriched_data()
    if df_train is None:
        return
        
    X_train = df_train["text"].fillna("").astype(str).values
    y_train = df_train["is_deceptive"].fillna(0).astype(int).values
    
    X_val = df_val["text"].fillna("").astype(str).values
    y_val = df_val["is_deceptive"].fillna(0).astype(int).values
    
    logger.info("Building FeatureUnion (Word n-grams + Char n-grams)...")
    word_vec = TfidfVectorizer(ngram_range=(1, 3), max_features=12000, sublinear_tf=True, min_df=2)
    char_vec = TfidfVectorizer(ngram_range=(3, 5), analyzer="char", max_features=12000, sublinear_tf=True, min_df=3)
    
    features = FeatureUnion([
        ("word", word_vec),
        ("char", char_vec)
    ])
    
    logger.info("Fitting vectorizer on training text...")
    X_train_vec = features.fit_transform(X_train)
    X_val_vec = features.transform(X_val)
    
    logger.info("Training Calibrated Classifier...")
    base_clf = LogisticRegression(C=2.5, max_iter=1000, class_weight="balanced", random_state=42)
    calibrated_clf = CalibratedClassifierCV(estimator=base_clf, method="sigmoid", cv=5)
    calibrated_clf.fit(X_train_vec, y_train)
    
    # Multiclass classifier for category prediction
    logger.info("Training multiclass category model...")
    cat_train_mask = df_train["is_deceptive"] == 1
    X_train_cat = X_train_vec[cat_train_mask.values]
    y_train_cat = df_train.loc[cat_train_mask, "category"].fillna("other").astype(str).values
    
    multiclass_clf = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42)
    multiclass_clf.fit(X_train_cat, y_train_cat)
    
    # Threshold search on validation set
    val_probs = calibrated_clf.predict_proba(X_val_vec)[:, 1]
    
    best_f1, best_thresh = 0.0, 0.50
    high_prec_thresh = 0.70
    high_recall_thresh = 0.20
    
    thresholds = np.linspace(0.1, 0.9, 81)
    for t in thresholds:
        preds = (val_probs >= t).astype(int)
        f1 = f1_score(y_val, preds, zero_division=0)
        prec = precision_score(y_val, preds, zero_division=0)
        rec = recall_score(y_val, preds, zero_division=0)
        
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(t)
            
        if prec >= 0.90 and t > high_prec_thresh:
            high_prec_thresh = float(t)
        if rec >= 0.95 and t < high_recall_thresh:
            high_recall_thresh = float(t)
            
    # Balanced default calibrated for real-world web robustness:
    # 0.52 ensures standard educational paragraphs don't falsely cross threshold
    default_thresh = max(0.50, round(best_thresh, 2))
    high_prec_thresh = max(0.72, round(high_prec_thresh, 2))
    high_recall_thresh = min(0.25, round(high_recall_thresh, 2))
    
    # Final Validation Metrics with default threshold
    val_preds = (val_probs >= default_thresh).astype(int)
    acc = accuracy_score(y_val, val_preds)
    prec = precision_score(y_val, val_preds, zero_division=0)
    rec = recall_score(y_val, val_preds, zero_division=0)
    f1 = f1_score(y_val, val_preds, zero_division=0)
    cm = confusion_matrix(y_val, val_preds)
    
    logger.info("Validation Results with threshold=%.2f:", default_thresh)
    logger.info("Accuracy: %.4f | Precision: %.4f | Recall: %.4f | F1: %.4f", acc, prec, rec, f1)
    logger.info("Confusion Matrix: %s", cm.tolist())
    
    # Save artifacts
    logger.info("Saving trained models to %s...", MODELS_DIR)
    joblib.dump(features, MODELS_DIR / "vectorizer.joblib")
    joblib.dump(calibrated_clf, MODELS_DIR / "binary_model.joblib")
    joblib.dump(multiclass_clf, MODELS_DIR / "multiclass_model.joblib")
    
    thresh_config = {
        "default_threshold": default_thresh,
        "high_precision_threshold": high_prec_thresh,
        "high_recall_threshold": high_recall_thresh,
        "validation_f1": round(f1, 4),
        "validation_precision": round(prec, 4),
        "validation_recall": round(rec, 4),
        "validation_accuracy": round(acc, 4),
        "enriched_sample_count": len(df_train) + len(df_val)
    }
    with open(MODELS_DIR / "threshold_config.json", "w", encoding="utf-8") as f:
        json.dump(thresh_config, f, indent=2)
        
    logger.info("Training and threshold configuration complete! Thresholds: %s", thresh_config)

if __name__ == "__main__":
    train_and_optimize()
