import json, glob, csv
from pathlib import Path

rows = []
for f in sorted(glob.glob('datasets/evaluation/live_20_sites/*.json')):
    d = json.load(open(f, encoding='utf-8'))
    for tf in d.get('top_findings', []):
        tf['site'] = d['site']
        tf['url'] = d['url']
        rows.append(tf)

audit = []
for i, r in enumerate(rows[:30]):
    ev = r.get('evidence_text', '')[:80]
    audit.append({
        "index": i + 1,
        "site": r['site'],
        "url": r['url'],
        "pattern_category": r['pattern_category'],
        "title": r['title'],
        "evidence_text": ev,
        "confidence": r.get('confidence'),
        "audit_label": "PENDING",
        "audit_notes": "",
    })

out_path = Path('documentation/v3/final_eval/manual_precision_audit.csv')
with out_path.open('w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(["index","site","url","pattern_category","title","evidence_text","confidence","audit_label","audit_notes"])
    for a in audit:
        w.writerow([a["index"], a["site"], a["url"], a["pattern_category"], a["title"], a["evidence_text"], a["confidence"], a["audit_label"], a["audit_notes"]])
print(f"Manual precision audit template saved to {out_path}")
print(f"{len(audit)} findings listed for manual review")
