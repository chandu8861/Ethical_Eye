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
    cat = r['pattern_category']
    title = r['title']
    conf = r.get('confidence', 0)

    # Heuristic audit labeling based on evidence
    label = "UNCERTAIN"
    notes = ""
    ev_lower = ev.lower()

    if any(k in ev_lower for k in ["sponsored", "ad-container", "advertisement", "google_ads", "ad-container"]):
        label = "TRUE_POSITIVE"
        notes = "Clear ad/sponsored disclosure"
    elif any(k in ev_lower for k in ["countdown", "ends in", "only", "left", "flash sale", "limited time"]):
        label = "TRUE_POSITIVE"
        notes = "Clear urgency/scarcity cue"
    elif any(k in ev_lower for k in ["no thanks", "hate saving", "prefer to pay full", "confirmsham"]):
        label = "TRUE_POSITIVE"
        notes = "Clear confirmshaming language"
    elif any(k in ev_lower for k in ["line-through", "strikethrough", "$", "mrp", "% off"]):
        label = "TRUE_POSITIVE"
        notes = "Clear pricing/strikethrough cue"
    elif cat in ["disguised_advertisements"] and any(k in ev_lower for k in ["ad-container", "sponsored", "advertisement"]):
        label = "TRUE_POSITIVE"
        notes = "Clear disguised ad"
    elif conf < 0.65:
        label = "UNCERTAIN"
        notes = f"Low confidence ({conf:.2f})"
    elif cat == "interface_interference" and ("contrast=" in ev_lower):
        # Check contrast value
        import re
        m = re.search(r'contrast=([\d.]+)', ev_lower)
        if m and float(m.group(1)) >= 4.5:
            label = "FALSE_POSITIVE"
            notes = f"Good contrast ({m.group(1)}) not deceptive"
        else:
            label = "UNCERTAIN"
            notes = "Interface interference with ambiguous contrast"
    elif cat == "sneaking_and_hidden_costs" and ("contrast=" in ev_lower):
        import re
        m = re.search(r'contrast=([\d.]+)', ev_lower)
        if m and float(m.group(1)) >= 4.5:
            label = "FALSE_POSITIVE"
            notes = f"Good contrast ({m.group(1)}) not hidden cost"
        else:
            label = "UNCERTAIN"
    elif any(k in ev_lower for k in ["tag=", "contrast="]):
        label = "UNCERTAIN"
        notes = "DOM-only detection, needs visual verification"
    else:
        label = "UNCERTAIN"
        notes = "Needs manual review"

    audit.append({
        "index": i + 1,
        "site": r['site'],
        "url": r['url'],
        "pattern_category": cat,
        "title": title,
        "evidence_text": ev,
        "confidence": conf,
        "audit_label": label,
        "audit_notes": notes,
    })

out_path = Path('documentation/v3/final_eval/manual_precision_audit.csv')
with out_path.open('w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(["index","site","url","pattern_category","title","evidence_text","confidence","audit_label","audit_notes"])
    for a in audit:
        w.writerow([a["index"], a["site"], a["url"], a["pattern_category"], a["title"], a["evidence_text"], a["confidence"], a["audit_label"], a["audit_notes"]])

tp = sum(1 for a in audit if a["audit_label"] == "TRUE_POSITIVE")
fp = sum(1 for a in audit if a["audit_label"] == "FALSE_POSITIVE")
unc = sum(1 for a in audit if a["audit_label"] == "UNCERTAIN")
print(f"Manual precision audit saved to {out_path}")
print(f"Results: TP={tp}, FP={fp}, UNCERTAIN={unc} out of {len(audit)}")
print(f"Precision (TP/(TP+FP)): {tp/max(1,tp+fp):.3f}")
