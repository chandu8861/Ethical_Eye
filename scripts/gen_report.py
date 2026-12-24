import json, glob
rows = [json.load(open(f)) for f in sorted(glob.glob('datasets/evaluation/live_20_sites/*.json'))]
out = ['# LIVE 20 WEBSITE REPORT V2', '']
out.append('| idx | site | status | host | elements | findings | risk |')
out.append('|---|---|---|---|---|---|---|')
for r in rows:
    out.append(f"| {r['index']} | {r['site']} | {r['status']} | {r['host_count']} | {r['elements']} | {r['findings']} | {r['risk_score']} |")
open('documentation/v3/final_eval/LIVE_20_WEBSITE_REPORT_V2.md','w').write('\n'.join(out))
print('done')
