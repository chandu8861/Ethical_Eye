import json, glob
rows = []
for f in sorted(glob.glob('datasets/evaluation/live_20_sites/*.json')):
    d = json.load(open(f))
    for tf in d.get('top_findings', []):
        tf['site'] = d['site']
        tf['url'] = d['url']
        rows.append(tf)
print(f'Total top findings: {len(rows)}')
for i, r in enumerate(rows[:30]):
    ev = r.get('evidence_text', '')[:60]
    print(f"{i+1}. {r['site']}: {r['pattern_category']} | {r['title']} | {ev} | conf={r.get('confidence')}")
