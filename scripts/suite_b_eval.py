"""
Item F: Suite B - Controlled HTML Ground-Truth Evaluation.
Serves 4 local HTML pages, scans through extension+backend, computes TP/FP/TN/FN.
"""
import json, time, os, sys, subprocess, urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
EXT = str((ROOT / "extension").resolve())
GT_DIR = ROOT / "documentation" / "v3" / "final_eval" / "ground_truth"
OUT = ROOT / "documentation" / "v3" / "final_eval" / "suite_b_results.json"

# Expected ground truth for each page
GROUND_TRUTH = {
    "dark_patterns.html": {
        "expected_has_findings": True,
        "expected_categories": ["price_comparison_prevention", "misdirection", "false_urgency", "false_scarcity", "social_proof", "confirmshaming", "disguised_advertisements", "sneaking_and_hidden_costs"],
        "min_findings": 3,
    },
    "clean_page.html": {
        "expected_has_findings": False,
        "expected_categories": [],
        "min_findings": 0,
    },
    "urgency_scarcity.html": {
        "expected_has_findings": True,
        "expected_categories": ["false_urgency", "false_scarcity", "social_proof"],
        "min_findings": 1,
    },
    "disguised_ads.html": {
        "expected_has_findings": True,
        "expected_categories": ["disguised_advertisements", "misdirection"],
        "min_findings": 1,
    },
}

sys.path.insert(0, str(ROOT))

# Start local HTTP server for ground truth pages
server_proc = subprocess.Popen(
    [sys.executable, "-m", "http.server", "8765"],
    cwd=str(GT_DIR),
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
time.sleep(2)

results = {}

with sync_playwright() as p:
    ctx = p.chromium.launch_persistent_context(
        user_data_dir=str(ROOT / ".tmp_ee_gt_profile"),
        headless=False,
        viewport={"width": 1366, "height": 900},
        locale="en-IN",
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        args=[f"--disable-extensions-except={EXT}", f"--load-extension={EXT}", "--disable-blink-features=AutomationControlled"],
    )
    page = ctx.new_page()
    bg = ctx.service_workers[0] if ctx.service_workers else None

    for page_name, gt in GROUND_TRUTH.items():
        url = f"http://127.0.0.1:8765/{page_name}"
        print(f"\n=== {page_name} ===")
        try:
            resp = page.goto(url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_timeout(4000)
            page.mouse.wheel(0, 1500)
            page.wait_for_timeout(2000)

            if bg:
                bg.evaluate("""async () => {
                  const tabs = await chrome.tabs.query({active:true,currentWindow:true});
                  if (tabs[0]) chrome.tabs.sendMessage(tabs[0].id, {type:'TRIGGER_SCAN'});
                }""")
            page.wait_for_timeout(15000)

            # Get findings via backend scan
            domres = bg.evaluate("""async () => {
              const tabs = await chrome.tabs.query({active:true,currentWindow:true});
              if (!tabs[0]) return null;
              return await new Promise(resolve => chrome.tabs.sendMessage(tabs[0].id, {type:'GET_DOM_ELEMENTS'}, resolve));
            }""")
            findings = []
            risk_score = 0
            if domres:
                payload = {
                    "origin": url,
                    "title": page.title(),
                    "elements": domres.get("elements", []),
                    "text_blocks": domres.get("text_blocks", []),
                    "mode": "balanced",
                    "metadata": {"elements_scanned": len(domres.get("elements", [])), "text_blocks_scanned": len(domres.get("text_blocks", [])), "is_full_page": True},
                }
                req = urllib.request.Request(
                    "http://127.0.0.1:8000/api/v1/scan",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = json.loads(r.read())
                findings = data.get("findings", []) or []
                risk_score = data.get("risk_score", 0)

            detected_categories = [f.get("pattern_category") for f in findings]
            has_findings = len(findings) > 0

            # Compute TP/FP/TN/FN
            expected_has = gt["expected_has_findings"]
            expected_cats = set(gt["expected_categories"])
            detected_cats = set(detected_categories)

            if expected_has and has_findings:
                # True positive: page has dark patterns and we detected some
                tp = len(detected_cats & expected_cats)
                fp = len(detected_cats - expected_cats)
                fn = len(expected_cats - detected_cats)
                tn = 0
            elif not expected_has and not has_findings:
                # True negative: clean page, no detections
                tp = 0
                fp = 0
                fn = 0
                tn = 1
            elif expected_has and not has_findings:
                # False negative: page has dark patterns but we missed them
                tp = 0
                fp = 0
                fn = len(expected_cats)
                tn = 0
            else:
                # False positive: clean page but we detected something
                tp = 0
                fp = len(detected_cats)
                fn = 0
                tn = 0

            acc = (tp + tn) / max(1, (tp + fp + fn + tn))
            precision = tp / max(1, (tp + fp))
            recall = tp / max(1, (tp + fn))
            f1 = 2 * precision * recall / max(1e-9, (precision + recall))

            results[page_name] = {
                "expected_has_findings": expected_has,
                "detected_has_findings": has_findings,
                "findings_count": len(findings),
                "risk_score": risk_score,
                "detected_categories": detected_categories,
                "expected_categories": list(expected_cats),
                "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                "accuracy": round(acc, 3),
                "precision": round(precision, 3),
                "recall": round(recall, 3),
                "f1": round(f1, 3),
            }
            print(f"  Findings: {len(findings)}, Risk: {risk_score}")
            print(f"  Detected cats: {detected_categories}")
            print(f"  TP={tp}, FP={fp}, TN={tn}, FN={fn}")
            print(f"  Acc={acc:.3f}, P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}")
        except Exception as e:
            print(f"  ERROR: {e}")
            results[page_name] = {"error": str(e)}

    ctx.close()

server_proc.terminate()
server_proc.wait()

# Aggregate
total_tp = sum(r.get("tp", 0) for r in results.values() if isinstance(r, dict) and "tp" in r)
total_fp = sum(r.get("fp", 0) for r in results.values() if isinstance(r, dict) and "fp" in r)
total_tn = sum(r.get("tn", 0) for r in results.values() if isinstance(r, dict) and "tn" in r)
total_fn = sum(r.get("fn", 0) for r in results.values() if isinstance(r, dict) and "fn" in r)
overall_acc = (total_tp + total_tn) / max(1, total_tp + total_fp + total_tn + total_fn)
overall_p = total_tp / max(1, total_tp + total_fp)
overall_r = total_tp / max(1, total_tp + total_fn)
overall_f1 = 2 * overall_p * overall_r / max(1e-9, (overall_p + overall_r))

summary = {
    "per_page": results,
    "aggregate": {
        "tp": total_tp, "fp": total_fp, "tn": total_tn, "fn": total_fn,
        "accuracy": round(overall_acc, 3),
        "precision": round(overall_p, 3),
        "recall": round(overall_r, 3),
        "f1": round(overall_f1, 3),
    },
}

OUT.write_text(json.dumps(summary, indent=2))
print(f"\nSuite B results saved to {OUT}")
print(f"Aggregate: TP={total_tp}, FP={total_fp}, TN={total_tn}, FN={total_fn}")
print(f"Acc={overall_acc:.3f}, P={overall_p:.3f}, R={overall_r:.3f}, F1={overall_f1:.3f}")
