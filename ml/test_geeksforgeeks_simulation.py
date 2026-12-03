"""
Simulation test for GeeksforGeeks article & ad detection in Ethical Eye.
Verifies:
1. Normal data (problem statements, run code, editorial, complexity) -> NOT flagged as dark patterns.
2. Ad containers (Google Ads, sponsored articles, download partner) -> FLAGGED as disguised ads.
"""
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.inference import EthicalEyeInferenceEngine

def run_geeksforgeeks_audit():
    engine = EthicalEyeInferenceEngine()
    
    # 1. Benign educational elements typical of GeeksforGeeks
    benign_elements = [
        {"selector": "button#run-code-btn", "tag_name": "button", "text": "Run Code", "width": 100, "height": 36, "contrast_ratio": 7.5},
        {"selector": "button#submit-solution-btn", "tag_name": "button", "text": "Submit Solution", "width": 120, "height": 36, "contrast_ratio": 8.0},
        {"selector": "a#editorial-tab", "tag_name": "a", "text": "Editorial & Approach", "width": 150, "height": 30, "contrast_ratio": 6.5},
        {"selector": "p.complexity-note", "tag_name": "p", "text": "Time Complexity: O(N log N) using merge sort.", "width": 400, "height": 24, "contrast_ratio": 12.0},
        {"selector": "a.topic-tag", "tag_name": "a", "text": "Topic: Dynamic Programming", "width": 180, "height": 28, "contrast_ratio": 7.0},
        {"selector": "button.discussions-btn", "tag_name": "button", "text": "View Discussions & Comments", "width": 160, "height": 32, "contrast_ratio": 6.0}
    ]
    
    # 2. Deceptive / Sponsored Ad elements often embedded on web pages
    ad_elements = [
        {"selector": "ins.adsbygoogle", "tag_name": "ins", "class_name": "adsbygoogle ad-container", "text": "Ads by Google: Top Online Courses with certificates", "width": 300, "height": 250, "contrast_ratio": 5.0},
        {"selector": "div.sponsored-outbrain", "tag_name": "div", "class_name": "sponsored-card outbrain-ad", "text": "Promoted Stories: Recommended for you by our partners", "width": 280, "height": 180, "contrast_ratio": 6.0},
        {"selector": "a.fake-download-btn", "tag_name": "a", "class_name": "btn fake-download", "text": "START DOWNLOAD (Sponsored)", "width": 200, "height": 45, "contrast_ratio": 9.0}
    ]
    
    print("=" * 60)
    print("GEEKSFORGEEKS AUDIT: TESTING BENIGN EDUCATIONAL ELEMENTS")
    print("=" * 60)
    benign_page = {
        "origin": "https://www.geeksforgeeks.org",
        "title": "Merge Sort - Data Structures and Algorithms",
        "elements": benign_elements
    }
    benign_result = engine.analyze_page(benign_page, mode="balanced")
    print(f"Risk Score: {benign_result['risk_score']} | Level: {benign_result['risk_level']}")
    print(f"Findings Count: {benign_result['findings_count']}")
    for f in benign_result['findings']:
        print(f"  - Flagged: {f['title']} on {f['element_selector']}")
        
    print("\n" + "=" * 60)
    print("GEEKSFORGEEKS AUDIT: TESTING AD & SPONSORED ELEMENTS")
    print("=" * 60)
    ad_page = {
        "origin": "https://www.geeksforgeeks.org",
        "title": "Merge Sort - Data Structures and Algorithms",
        "elements": benign_elements + ad_elements
    }
    ad_result = engine.analyze_page(ad_page, mode="balanced")
    print(f"Risk Score: {ad_result['risk_score']} | Level: {ad_result['risk_level']}")
    print(f"Findings Count: {ad_result['findings_count']}")
    for f in ad_result['findings']:
        print(f"  - Flagged: [{f['pattern_category']}] {f['title']} on {f['element_selector']}")
        
    # Assertions
    assert benign_result['findings_count'] == 0, f"Expected 0 false alarms on benign educational page, got {benign_result['findings_count']}"
    assert ad_result['findings_count'] >= 2, f"Expected at least 2 ad/deceptive findings, got {ad_result['findings_count']}"
    print("\nSUCCESS: All GeeksforGeeks educational & ad test assertions passed!")

if __name__ == "__main__":
    run_geeksforgeeks_audit()
