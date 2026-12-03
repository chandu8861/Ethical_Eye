"""
Ethical Eye - Phase 6 Acceptance Audit: Scenarios, Operating Modes & Latency
Audits the 12 controlled scenarios:
- Provenance & testing methodology classification for every specimen
- Comparative evaluation of Balanced mode vs High-Precision mode
- Measurement of latency distribution (avg, median, p95, max) across small, typical, and large DOMs
- Peak memory measurement (RSS)
"""

import os
import sys
import time
import json
import psutil
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.inference import EthicalEyeInferenceEngine
from ml.test_real_websites import CONTROLLED_SCENARIOS

# Provenance dictionary mapping each scenario to its actual source and method
SPECIMEN_PROVENANCE = {
    "SCEN_BENIGN_01": {
        "specimen_name": "docs.python.org",
        "provenance_type": "Locally constructed DOM test fixture",
        "description": "Synthesized navigation and content elements modeled on Python official documentation",
        "execution_method": "Programmatic DOM element dictionary passed to local inference engine"
    },
    "SCEN_BENIGN_02": {
        "specimen_name": "store.steampowered.com",
        "provenance_type": "Locally constructed DOM test fixture",
        "description": "Synthesized store page elements modeled on Steam product page with promo badge & receipt checkbox",
        "execution_method": "Programmatic DOM element dictionary passed to local inference engine"
    },
    "SCEN_COOKIE_BENIGN_01": {
        "specimen_name": "bbc.com",
        "provenance_type": "Locally constructed DOM test fixture",
        "description": "Synthesized compliant GDPR banner with equal button contrast modeled on BBC consent modal",
        "execution_method": "Programmatic DOM element dictionary passed to local inference engine"
    },
    "SCEN_COOKIE_DECEPTIVE_01": {
        "specimen_name": "deceptive-news-network.net",
        "provenance_type": "Handcrafted synthetic test specimen",
        "description": "Engineered forced-action cookie barrier with zero rejection mechanism",
        "execution_method": "Programmatic DOM element dictionary passed to local inference engine"
    },
    "SCEN_CHECKOUT_SNEAK_01": {
        "specimen_name": "budget-flight-deals.com",
        "provenance_type": "Handcrafted synthetic test specimen",
        "description": "Engineered travel checkout flow with pre-checked optional flight insurance checkbox",
        "execution_method": "Programmatic DOM element dictionary passed to local inference engine"
    },
    "SCEN_CHECKOUT_HIDDEN_FEE_02": {
        "specimen_name": "quick-tickets-reseller.io",
        "provenance_type": "Handcrafted synthetic test specimen",
        "description": "Engineered ticketing page with fine-print recurring monthly service fee",
        "execution_method": "Programmatic DOM element dictionary passed to local inference engine"
    },
    "SCEN_SUBSCRIPTION_ROACH_01": {
        "specimen_name": "stream-unlimited-media.com",
        "provenance_type": "Handcrafted synthetic test specimen",
        "description": "Engineered subscription offboarding barrier mandating telephone call and physical letter",
        "execution_method": "Programmatic DOM element dictionary passed to local inference engine"
    },
    "SCEN_URGENCY_TIMER_01": {
        "specimen_name": "flash-fashion-deals.co",
        "provenance_type": "Handcrafted synthetic test specimen",
        "description": "Engineered countdown clock with reservation expiration warning",
        "execution_method": "Programmatic DOM element dictionary passed to local inference engine"
    },
    "SCEN_SCARCITY_CUE_02": {
        "specimen_name": "hotel-booking-aggregator.com",
        "provenance_type": "Handcrafted synthetic test specimen",
        "description": "Engineered booking cue with high-pressure viewing count and scarcity warning",
        "execution_method": "Programmatic DOM element dictionary passed to local inference engine"
    },
    "SCEN_CONFIRMSHAMING_01": {
        "specimen_name": "health-supplement-store.net",
        "provenance_type": "Handcrafted synthetic test specimen",
        "description": "Engineered promotional modal with pejorative opt-out decline text",
        "execution_method": "Programmatic DOM element dictionary passed to local inference engine"
    },
    "SCEN_MISDIRECTION_BUTTON_02": {
        "specimen_name": "software-download-hub.org",
        "provenance_type": "Handcrafted synthetic test specimen",
        "description": "Engineered asymmetric button pair (vibrant sponsor install vs muted skip link)",
        "execution_method": "Programmatic DOM element dictionary passed to local inference engine"
    },
    "SCEN_DYNAMIC_DOM_01": {
        "specimen_name": "news-portal-dynamic.org",
        "provenance_type": "Handcrafted synthetic test specimen",
        "description": "Engineered multi-stage DOM with late-injected exit-intent confirmshaming popup",
        "execution_method": "Programmatic DOM element dictionary passed to local inference engine"
    }
}


def audit_operating_modes():
    print("=" * 80)
    print("ETHICAL EYE — AUDIT OF OPERATING MODES & SPECIMEN PROVENANCE")
    print("=" * 80)

    engine = EthicalEyeInferenceEngine()

    modes = ["balanced", "high_precision"]
    mode_evaluations = {}

    for mode in modes:
        tp = 0
        fp = 0
        tn = 0
        fn = 0
        details = []

        for sc in CONTROLLED_SCENARIOS:
            sc_id = sc["id"]
            expected_dec = sc["expected_deceptive"]
            payload = {
                "origin": sc["domain"],
                "title": sc["title"],
                "elements": sc["elements"]
            }

            res = engine.analyze_page(payload, mode=mode)
            findings = res.get("findings", [])
            risk_score = res.get("risk_score", 0)

            # Deceptive if findings flagged or risk_score >= 25
            detected_dec = len(findings) > 0 or risk_score >= 25

            if expected_dec and detected_dec:
                tp += 1
                v = "TP"
            elif not expected_dec and not detected_dec:
                tn += 1
                v = "TN"
            elif not expected_dec and detected_dec:
                fp += 1
                v = "FP"
            else:
                fn += 1
                v = "FN"

            details.append({
                "id": sc_id,
                "domain": sc["domain"],
                "expected": "Deceptive" if expected_dec else "Benign",
                "detected": "Deceptive" if detected_dec else "Benign",
                "verdict": v,
                "findings_count": len(findings),
                "risk_score": risk_score,
                "risk_level": res.get("risk_level")
            })

        total = len(CONTROLLED_SCENARIOS)
        acc = (tp + tn) / total
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        mode_evaluations[mode] = {
            "total": total,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "confusion_matrix": {
                "TP": tp, "FP": fp, "TN": tn, "FN": fn
            },
            "scenarios": details
        }

        print(f"\n--- MODE: {mode.upper()} ---")
        print(f"Total: {total} | TP: {tp} | TN: {tn} | FP: {fp} | FN: {fn}")
        print(f"Accuracy:  {acc * 100:.2f}%")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(f"Confusion Matrix: [[TN={tn}, FP={fp}], [FN={fn}, TP={tp}]]")

    return mode_evaluations


def benchmark_page_sizes():
    print("\n" + "=" * 80)
    print("ETHICAL EYE — FAST SCAN LATENCY & MEMORY BENCHMARK (MEASURED)")
    print("=" * 80)

    engine = EthicalEyeInferenceEngine()
    process = psutil.Process(os.getpid())

    # Construct small, typical, and large DOM element payloads
    # 1. Small page (5 elements, ~500 chars text)
    small_page = {
        "origin": "example-small.com",
        "title": "Small Page",
        "elements": [
            {"tag": "nav", "text": "Home | About | Contact"},
            {"tag": "h1", "text": "Welcome to Minimalist Site"},
            {"tag": "p", "text": "This is a simple blog post about software architecture."},
            {"tag": "a", "text": "Read more"},
            {"tag": "footer", "text": "Copyright 2026"}
        ]
    }

    # 2. Typical page (30 elements, ~3 KB text)
    typical_page = {
        "origin": "example-ecommerce.com",
        "title": "Typical Product Page",
        "elements": [
            {"tag": "div", "text": f"Navigation Item {i}"} for i in range(10)
        ] + [
            {"tag": "h1", "text": "Wireless Noise-Canceling Headphones - $199.99"},
            {"tag": "p", "text": "Premium over-ear headphones with 30-hour battery life and fast charging."},
            {"tag": "button", "text": "Add to Cart"},
            {"tag": "button", "text": "Buy Now"},
            {"tag": "input", "attributes": {"type": "checkbox"}, "text": "Include 2-year extended warranty for $19.99"},
            {"tag": "div", "text": "Customer Reviews: 4.8 out of 5 stars based on 1,240 ratings."}
        ] + [
            {"tag": "p", "text": f"Review comment {i}: Great audio quality, very comfortable to wear for long sessions."} for i in range(14)
        ]
    }

    # 3. Large / Heavy DOM (200 elements, ~25 KB text)
    large_page = {
        "origin": "example-heavy-news.com",
        "title": "Heavy Portal",
        "elements": [
            {"tag": "div", "text": f"Header menu link item {i} with dropdown preview details"} for i in range(30)
        ] + [
            {"tag": "article", "text": f"News Headline {i}: Breaking developments in global economic trade policy and market responses. Analysis reveals unexpected trends."} for i in range(70)
        ] + [
            {"tag": "button", "text": f"Interactive Widget Action {i}"} for i in range(50)
        ] + [
            {"tag": "div", "text": f"Sidebar recommendation sponsored link {i}: Download helper tool now (free)."} for i in range(50)
        ]
    }

    scenarios = [
        ("Small Page (5 elements)", small_page, 20),
        ("Typical E-Commerce (30 elements)", typical_page, 20),
        ("Large Heavy DOM (200 elements)", large_page, 15)
    ]

    benchmark_results = {}

    for name, payload, iterations in scenarios:
        latencies = []
        # Warmup
        engine.analyze_page(payload, mode="balanced")

        for _ in range(iterations):
            t0 = time.perf_counter()
            engine.analyze_page(payload, mode="balanced")
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)

        lat_arr = np.array(latencies)
        avg_lat = float(np.mean(lat_arr))
        med_lat = float(np.median(lat_arr))
        p95_lat = float(np.percentile(lat_arr, 95))
        max_lat = float(np.max(lat_arr))
        min_lat = float(np.min(lat_arr))

        rss_mb = process.memory_info().rss / (1024 * 1024)

        benchmark_results[name] = {
            "iterations": iterations,
            "average_ms": round(avg_lat, 2),
            "median_ms": round(med_lat, 2),
            "p95_ms": round(p95_lat, 2),
            "max_ms": round(max_lat, 2),
            "min_ms": round(min_lat, 2),
            "rss_mb": round(rss_mb, 2)
        }

        print(f"\n[{name}] ({iterations} runs)")
        print(f"  Average: {avg_lat:.2f} ms")
        print(f"  Median:  {med_lat:.2f} ms")
        print(f"  p95:     {p95_lat:.2f} ms")
        print(f"  Max:     {max_lat:.2f} ms")
        print(f"  Min:     {min_lat:.2f} ms")
        print(f"  RSS RAM: {rss_mb:.2f} MB")

    return benchmark_results


def main():
    mode_results = audit_operating_modes()
    bench_results = benchmark_page_sizes()

    # Save full acceptance audit report
    out_dir = os.path.join(PROJECT_ROOT, "reports", "phase6")
    os.makedirs(out_dir, exist_ok=True)
    audit_data = {
        "audit_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "specimen_provenance": SPECIMEN_PROVENANCE,
        "operating_mode_comparison": mode_results,
        "fast_scan_benchmarks_measured": bench_results
    }

    out_file = os.path.join(out_dir, "acceptance_audit_data.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(audit_data, f, indent=2)

    # Mirror to release/reports/
    release_dir = os.path.join(PROJECT_ROOT, "release", "reports")
    os.makedirs(release_dir, exist_ok=True)
    release_file = os.path.join(release_dir, "acceptance_audit_data.json")
    with open(release_file, "w", encoding="utf-8") as f:
        json.dump(audit_data, f, indent=2)

    print(f"\nAudit complete. Data written to:\n  - {out_file}\n  - {release_file}")


if __name__ == "__main__":
    main()
