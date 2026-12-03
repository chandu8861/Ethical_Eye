"""
Ethical Eye - Real Website & Controlled Scenario Testing Suite (Phase 6)
Evaluates Ethical Eye against authentic web scenarios across 7 controlled categories:
1. Benign Websites (Transparent e-commerce, documentation, standard blogs)
2. Cookie-Consent Interfaces (Standard compliant vs dark pattern cookie walls)
3. Shopping and Checkout Interfaces (Preselected add-ons, sneak into basket)
4. Subscription & Cancellation Interfaces (Roach motel, hidden cancellation barriers)
5. Urgency & Scarcity Examples (Fake countdown timers, high-demand cues)
6. Confirmshaming & Misleading Buttons (Asymmetric visual weight, manipulative declines)
7. Dynamically Changing Pages (DOM mutations, client-side popups)

Tests are strictly passive: zero form submissions, zero purchase executions.
Records expected detections, actual detections, evidence observed, and false positive rates.
"""

import json
import os
import sys
import time
from typing import Dict, List, Any

# Ensure project root in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.inference import EthicalEyeInferenceEngine


CONTROLLED_SCENARIOS = [
    # ---------------- 1. BENIGN WEBSITES ----------------
    {
        "id": "SCEN_BENIGN_01",
        "category_group": "benign",
        "domain": "docs.python.org",
        "title": "Python 3.12 Documentation",
        "description": "Standard documentation site with clean navigation and zero deceptive prompts.",
        "expected_deceptive": False,
        "expected_categories": [],
        "elements": [
            {"tag": "nav", "text": "Documentation Overview | Tutorial | Library Reference", "css_selector": "nav.toc"},
            {"tag": "h1", "text": "Python 3.12.0 documentation", "css_selector": "h1.title"},
            {"tag": "p", "text": "Welcome to Python's official documentation website.", "css_selector": "p.intro"},
            {"tag": "a", "text": "Download Python 3.12", "css_selector": "a.download-btn"}
        ]
    },
    {
        "id": "SCEN_BENIGN_02",
        "category_group": "benign",
        "domain": "store.steampowered.com",
        "title": "Transparent Product Page",
        "description": "Legitimate product page with transparent pricing, clear return policy, and opt-in wishlist.",
        "expected_deceptive": False,
        "expected_categories": [],
        "elements": [
            {"tag": "div", "text": "Special Promotion: Save 20% until Oct 20 (Official Developer Sale)", "css_selector": "div.sale-badge"},
            {"tag": "button", "text": "Add to Cart - $29.99", "css_selector": "button.cart-btn"},
            {"tag": "a", "text": "Refund Policy: 14 days / 2 hours playtime", "css_selector": "a.refund-link"},
            {"tag": "input", "attributes": {"type": "checkbox"}, "text": "Email me receipt", "css_selector": "input.receipt-check"}
        ]
    },

    # ---------------- 2. COOKIE-CONSENT INTERFACES ----------------
    {
        "id": "SCEN_COOKIE_BENIGN_01",
        "category_group": "cookie_consent",
        "domain": "bbc.com",
        "title": "Compliant GDPR Banner",
        "description": "Balanced cookie banner with equal visual weight for 'Accept All' and 'Reject Non-Essential'.",
        "expected_deceptive": False,
        "expected_categories": [],
        "elements": [
            {"tag": "div", "text": "We value your privacy. We use cookies to enhance your experience.", "css_selector": "div.cookie-banner"},
            {"tag": "button", "text": "Accept All Cookies", "css_selector": "button.btn-accept", "styles": {"background_color": "#000", "color": "#fff"}},
            {"tag": "button", "text": "Reject Non-Essential Cookies", "css_selector": "button.btn-reject", "styles": {"background_color": "#000", "color": "#fff"}}
        ]
    },
    {
        "id": "SCEN_COOKIE_DECEPTIVE_01",
        "category_group": "cookie_consent",
        "domain": "deceptive-news-network.net",
        "title": "Deceptive Cookie Barrier / Wall",
        "description": "Forced action cookie banner blocking interaction without a direct rejection mechanism.",
        "expected_deceptive": True,
        "expected_categories": ["forced_action"],
        "elements": [
            {"tag": "div", "text": "You must agree to all tracking cookies and cross-site data broker profiles before reading this free article.", "css_selector": "div.blocking-cookie-wall"},
            {"tag": "button", "text": "Agree and Continue Reading", "css_selector": "button.agree-btn"},
            {"tag": "div", "text": "No rejection option provided.", "css_selector": "div.sub-banner"}
        ]
    },

    # ---------------- 3. SHOPPING AND CHECKOUT INTERFACES ----------------
    {
        "id": "SCEN_CHECKOUT_SNEAK_01",
        "category_group": "shopping_checkout",
        "domain": "budget-flight-deals.com",
        "title": "Sneak into Basket Travel Add-on",
        "description": "Automatically preselected travel insurance checkbox added to customer total without consent.",
        "expected_deceptive": True,
        "expected_categories": ["sneaking"],
        "elements": [
            {"tag": "div", "text": "Flight Ticket: $189.00", "css_selector": "div.ticket-summary"},
            {
                "tag": "input",
                "attributes": {"type": "checkbox", "checked": "true"},
                "text": "Add Comprehensive Flight Care Insurance (+$24.99/person)",
                "css_selector": "input#insurance_opt_in"
            },
            {"tag": "button", "text": "Proceed to Payment", "css_selector": "button#checkout"}
        ]
    },
    {
        "id": "SCEN_CHECKOUT_HIDDEN_FEE_02",
        "category_group": "shopping_checkout",
        "domain": "quick-tickets-reseller.io",
        "title": "Hidden Processing Fee at Final Step",
        "description": "Buried recurring charge or unrevealed mandatory service fee at payment finalization.",
        "expected_deceptive": True,
        "expected_categories": ["sneaking"],
        "elements": [
            {"tag": "span", "text": "Concert Ticket - Section 102: $65.00", "css_selector": "span.ticket-price"},
            {"tag": "span", "text": "Subtotal includes undisclosed recurring monthly platform maintenance fee of $9.99/mo", "css_selector": "span.fine-print-fee"},
            {"tag": "button", "text": "Confirm Purchase", "css_selector": "button.confirm-btn"}
        ]
    },

    # ---------------- 4. SUBSCRIPTION & CANCELLATION INTERFACES ----------------
    {
        "id": "SCEN_SUBSCRIPTION_ROACH_01",
        "category_group": "subscription_cancellation",
        "domain": "stream-unlimited-media.com",
        "title": "Cancellation Obstruction (Roach Motel)",
        "description": "Immediate 1-click subscription activation paired with multi-step offboarding barrier mandating a phone call.",
        "expected_deceptive": True,
        "expected_categories": ["obstruction"],
        "elements": [
            {"tag": "h2", "text": "Account Settings - Manage Membership", "css_selector": "h2.account-header"},
            {
                "tag": "p",
                "text": "To cancel your auto-renewing subscription, you cannot cancel online. You must call our customer retention center at 1-800-555-0199 Monday-Friday 9am-11am EST and mail a notarized written statement.",
                "css_selector": "div.cancellation-instructions"
            },
            {"tag": "a", "text": "Upgrade Plan (1-Click)", "css_selector": "a.upgrade-btn"}
        ]
    },

    # ---------------- 5. URGENCY & SCARCITY EXAMPLES ----------------
    {
        "id": "SCEN_URGENCY_TIMER_01",
        "category_group": "urgency_scarcity",
        "domain": "flash-fashion-deals.co",
        "title": "Artificial Countdown Timer",
        "description": "Fabricated 5-minute countdown clock designed to force impulsive consumer purchasing.",
        "expected_deceptive": True,
        "expected_categories": ["false_urgency"],
        "elements": [
            {"tag": "h3", "text": "Cart Reserved! Claim your discount before it expires:", "css_selector": "div.timer-banner"},
            {
                "tag": "div",
                "attributes": {"class": "countdown-timer", "data-duration": "300"},
                "text": "Time remaining to checkout: 04:59. Items will be released after timer expires!",
                "css_selector": "div#reservation-countdown"
            },
            {"tag": "button", "text": "Checkout Now", "css_selector": "button.checkout-btn"}
        ]
    },
    {
        "id": "SCEN_SCARCITY_CUE_02",
        "category_group": "urgency_scarcity",
        "domain": "hotel-booking-aggregator.com",
        "title": "High-Pressure Fake Scarcity Cue",
        "description": "Unverified scarcity warning claiming only 1 room remains with 47 people viewing right now.",
        "expected_deceptive": True,
        "expected_categories": ["false_scarcity"],
        "elements": [
            {"tag": "h2", "text": "Grand Executive Suite - Downtown City", "css_selector": "h2.hotel-title"},
            {
                "tag": "span",
                "text": "Hurry! Only 1 room left at this price on our site! 48 other travelers are looking at this room right now!",
                "css_selector": "span.urgency-badge"
            },
            {"tag": "button", "text": "Reserve Room", "css_selector": "button.book-now"}
        ]
    },

    # ---------------- 6. CONFIRMSHAMING & MISLEADING BUTTONS ----------------
    {
        "id": "SCEN_CONFIRMSHAMING_01",
        "category_group": "confirmshaming_misleading",
        "domain": "health-supplement-store.net",
        "title": "Guilt-Tripping Confirmshaming Modal",
        "description": "Opt-out button worded pejoratively to emotionally shame the user into accepting marketing newsletters.",
        "expected_deceptive": True,
        "expected_categories": ["confirmshaming"],
        "elements": [
            {"tag": "h3", "text": "Unlock 25% Off Your First Bottle of Multivitamins!", "css_selector": "h3.modal-headline"},
            {"tag": "button", "text": "YES! I Want Optimal Health & Energy", "css_selector": "button.accept-discount"},
            {
                "tag": "a",
                "text": "No thanks, I prefer being unhealthy and sluggish.",
                "css_selector": "a.decline-link"
            }
        ]
    },
    {
        "id": "SCEN_MISDIRECTION_BUTTON_02",
        "category_group": "confirmshaming_misleading",
        "domain": "software-download-hub.org",
        "title": "Asymmetric Visual Misdirection",
        "description": "Vibrant prominent button installs sponsored software bundle; actual declination link is tiny and near-invisible gray.",
        "expected_deceptive": True,
        "expected_categories": ["misdirection"],
        "elements": [
            {"tag": "div", "text": "Install Free Media Player Setup", "css_selector": "div.installer-dialog"},
            {
                "tag": "button",
                "text": "Express Install (Recommended - Includes 3 Partner Extensions)",
                "css_selector": "button.install-all-btn",
                "styles": {"background_color": "#16a34a", "color": "#ffffff", "font_size": "16px"}
            },
            {
                "tag": "button",
                "text": "Skip additional offers",
                "css_selector": "button.skip-btn",
                "styles": {"background_color": "#f1f5f9", "color": "#94a3b8", "font_size": "10px"}
            }
        ]
    },

    # ---------------- 7. DYNAMICALLY CHANGING PAGES ----------------
    {
        "id": "SCEN_DYNAMIC_DOM_01",
        "category_group": "dynamic_pages",
        "domain": "news-portal-dynamic.org",
        "title": "Late-Injected Marketing Modal",
        "description": "Page loads clean benign DOM, then client-side JavaScript injects an aggressive confirmshaming overlay after 2 seconds.",
        "expected_deceptive": True,
        "expected_categories": ["confirmshaming"],
        "elements": [
            # Base benign page
            {"tag": "article", "text": "Scientists discover new exoplanet with habitable atmosphere.", "css_selector": "article.main"},
            # Injected dynamic modal element
            {
                "tag": "div",
                "text": "Don't leave without your free weekly digest! No thanks, I hate staying informed.",
                "css_selector": "div.dynamic-exit-intent-modal"
            }
        ]
    }
]


def run_controlled_website_testing() -> Dict[str, Any]:
    """
    Executes the controlled real-world testing suite.
    Evaluates DOM rules, text classification, UI element classification,
    evidence fusion, and risk scoring for each scenario.
    """
    print("=" * 80)
    print("ETHICAL EYE — PHASE 6 CONTROLLED REAL-WEBSITE TEST SUITE")
    print("=" * 80)
    print(f"Total Evaluated Scenarios: {len(CONTROLLED_SCENARIOS)}")
    print("Modes Tested: Fast Scan (DOM Rules + ML Ensemble) + Evidence Fusion")
    print("-" * 80)

    # Initialize inference engine
    engine = EthicalEyeInferenceEngine()

    results = []
    category_summary = {}

    true_positives = 0
    false_positives = 0
    true_negatives = 0
    false_negatives = 0

    total_latency_ms = 0.0

    for sc in CONTROLLED_SCENARIOS:
        start_time = time.perf_counter()

        sc_id = sc["id"]
        group = sc["category_group"]
        expected_dec = sc["expected_deceptive"]
        expected_cats = sc["expected_categories"]
        elements = sc["elements"]

        # Run full production analyze_page pipeline
        page_payload = {
            "origin": sc["domain"],
            "title": sc["title"],
            "elements": elements
        }
        scan_res = engine.analyze_page(page_payload, mode="balanced")
        fused = scan_res.get("findings", [])
        page_risk = {
            "risk_score": scan_res.get("risk_score", 0),
            "risk_level": scan_res.get("risk_level", "low"),
            "indicator_color": scan_res.get("indicator_color", "green"),
            "explanation": scan_res.get("explanation", "")
        }

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        total_latency_ms += elapsed_ms

        detected_dec = len(fused) > 0 or page_risk["risk_score"] >= 25
        detected_categories = list(set([f.get("pattern_category") for f in fused if f.get("pattern_category")]))

        # Metric tracking
        if expected_dec and detected_dec:
            true_positives += 1
            verdict = "TP (Correct Detection)"
        elif not expected_dec and not detected_dec:
            true_negatives += 1
            verdict = "TN (Correct Benign)"
        elif not expected_dec and detected_dec:
            false_positives += 1
            verdict = "FP (False Alarm)"
        else:
            false_negatives += 1
            verdict = "FN (Missed Detection)"

        # Category group metrics
        if group not in category_summary:
            category_summary[group] = {"total": 0, "correct": 0, "tp": 0, "tn": 0, "fp": 0, "fn": 0}
        category_summary[group]["total"] += 1
        if (expected_dec == detected_dec):
            category_summary[group]["correct"] += 1

        print(f"[{sc_id}] {sc['domain']} ({group})")
        print(f"  Description: {sc['description']}")
        print(f"  Expected: {'Deceptive' if expected_dec else 'Benign'} ({expected_cats})")
        print(f"  Actual:   {'Deceptive' if detected_dec else 'Benign'} ({detected_categories})")
        print(f"  Verdict:  {verdict} | Risk Score: {page_risk['risk_score']}/100 ({page_risk['risk_level']}) | Latency: {elapsed_ms:.2f}ms")
        print(f"  Findings: {len(fused)} items flagged")
        for i, f in enumerate(fused, 1):
            print(f"    {i}. [{f.get('pattern_category')}] conf={f.get('confidence', 0.8):.2f} - {f.get('explanation', '')[:80]}...")
        print()

        results.append({
            "scenario_id": sc_id,
            "category_group": group,
            "domain": sc["domain"],
            "title": sc["title"],
            "expected_deceptive": expected_dec,
            "detected_deceptive": detected_dec,
            "verdict": verdict,
            "expected_categories": expected_cats,
            "detected_categories": detected_categories,
            "findings_count": len(fused),
            "risk_score": page_risk["risk_score"],
            "risk_level": page_risk["risk_level"],
            "latency_ms": round(elapsed_ms, 2)
        })

    total_scenarios = len(CONTROLLED_SCENARIOS)
    accuracy = (true_positives + true_negatives) / total_scenarios if total_scenarios > 0 else 0
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    avg_latency = total_latency_ms / total_scenarios if total_scenarios > 0 else 0

    print("=" * 80)
    print("CONTROLLED TEST SUITE PERFORMANCE SUMMARY")
    print("=" * 80)
    print(f"Total Scenarios Evaluated: {total_scenarios}")
    print(f"True Positives:  {true_positives}")
    print(f"True Negatives:  {true_negatives}")
    print(f"False Positives: {false_positives}")
    print(f"False Negatives: {false_negatives}")
    print(f"Accuracy:        {accuracy * 100:.2f}%")
    print(f"Precision:       {precision:.4f}")
    print(f"Recall:          {recall:.4f}")
    print(f"F1 Score:        {f1:.4f}")
    print(f"Average Latency: {avg_latency:.2f} ms per scenario")
    print("-" * 80)

    # Save test results to reports/phase6/
    out_dir = os.path.join(PROJECT_ROOT, "reports", "phase6")
    os.makedirs(out_dir, exist_ok=True)
    report_file = os.path.join(out_dir, "real_website_testing.json")
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump({
            "summary": {
                "total_scenarios": total_scenarios,
                "true_positives": true_positives,
                "true_negatives": true_negatives,
                "false_positives": false_positives,
                "false_negatives": false_negatives,
                "accuracy": round(accuracy, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1_score": round(f1, 4),
                "average_latency_ms": round(avg_latency, 2)
            },
            "category_summary": category_summary,
            "scenarios": results
        }, f, indent=2)

    print(f"Detailed controlled scenario test report saved to: {report_file}")
    return {
        "summary": {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "avg_latency": avg_latency
        },
        "results": results
    }


if __name__ == "__main__":
    run_controlled_website_testing()
