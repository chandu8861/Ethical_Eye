import csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FE = ROOT / "documentation" / "v3" / "final_eval"

ablation_path = FE / "component_ablation_v3.csv"
with ablation_path.open('w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(["suite","site","rules_findings","text_findings","ui_findings","opencv_findings","full_hybrid_findings","risk_score"])
    
    # Load sweep data for 20 live sites
    import glob
    sweep_rows = []
    for fpath in sorted(glob.glob(str(ROOT / "datasets" / "evaluation" / "live_20_sites" / "*.json"))):
        sweep_rows.append(json.load(open(fpath, encoding='utf-8')))
    
    for r in sweep_rows:
        if r.get("status") == "LIVE":
            w.writerow(["Suite C (Live)", r['site'], 
                        r.get('rules_findings',0), r.get('text_findings',0), 
                        r.get('ui_findings',0), r.get('opencv_findings',0),
                        r.get('findings',0), r.get('risk_score',0)])
    
    # Suite B results
    suite_b_path = FE / "suite_b_results.json"
    if suite_b_path.exists():
        suite_b = json.loads(suite_b_path.read_text())
        for page, r in suite_b.get("per_page", {}).items():
            if "error" not in r:
                w.writerow(["Suite B (Ground Truth)", page,
                            r.get('tp',0), r.get('fp',0), r.get('tn',0), r.get('fn',0),
                            r.get('findings_count',0), r.get('risk_score',0)])

print(f"Component ablation CSV saved to {ablation_path}")
