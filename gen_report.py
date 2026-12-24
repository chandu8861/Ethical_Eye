import json, glob, csv, os, re

BASE = "C:/Users/chand/Projects/Ethical_Eye"
src_dir = BASE + "/datasets/evaluation/live_20_sites/*.json"
out_dir = BASE + "/documentation/v3/final_eval"
os.makedirs(out_dir, exist_ok=True)

def sev_rank(s):
    return {"high": 3, "medium": 2, "low": 1}.get((s or "").lower(), 0)

files = sorted(glob.glob(src_dir), key=lambda p: int(re.search(r"(\d+)", os.path.basename(p)).group(1)))

sites = []
all_top_findings = []

for fp in files:
    with open(fp, "r", encoding="utf-8") as f:
        d = json.load(f)
    m = re.search(r"(\d+)", os.path.basename(fp))
    idx = int(d.get("index") or m.group(1))
    site = d.get("site")
    cls = d.get("class")
    url = d.get("url")
    status = d.get("status")
    http_status = d.get("http_status")
    host_count = d.get("host_count")
    shadow_count = d.get("shadow_count")
    elements = d.get("elements")
    findings = d.get("findings")
    risk_score = d.get("risk_score")
    rules = d.get("rules_findings", 0)
    text = d.get("text_findings", 0)
    ui = d.get("ui_findings", 0)
    opencv = d.get("opencv_findings", 0)
    backend_only = text + ui + rules
    duration = d.get("duration_ms")

    top = d.get("top_findings", []) or []
    top5 = top[:5]
    site_findings = []
    for tf in top5:
        rec = {
            "site": site, "index": idx,
            "finding_id": tf.get("finding_id"),
            "pattern_category": tf.get("pattern_category"),
            "pattern_subtype": tf.get("pattern_subtype"),
            "title": tf.get("title"),
            "confidence": tf.get("confidence"),
            "severity": tf.get("severity"),
            "detector": tf.get("detector"),
            "stage": tf.get("stage"),
        }
        site_findings.append(rec)
        all_top_findings.append(rec)

    sites.append({
        "index": idx, "site": site, "class": cls, "url": url, "status": status,
        "http_status": http_status, "host_count": host_count, "shadow_count": shadow_count,
        "elements": elements, "findings": findings, "risk_score": risk_score,
        "rules_findings": rules, "text_findings": text, "ui_findings": ui,
        "opencv_findings": opencv, "backend_only_findings": backend_only,
        "duration_ms": duration, "top5": site_findings,
    })

detailed_path = out_dir + "/live_20_sites_detailed.csv"
detailed_fields = ["index","site","class","url","status","http_status","host_count","shadow_count",
    "elements","findings","risk_score","rules_findings","text_findings","ui_findings","opencv_findings",
    "backend_only_findings","duration_ms"]
with open(detailed_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=detailed_fields)
    w.writeheader()
    for s in sites:
        row = {k: s[k] for k in detailed_fields}
        w.writerow(row)

ablation_path = out_dir + "/component_ablation_v3.csv"
agg_text = sum(s["text_findings"] for s in sites)
agg_ui = sum(s["ui_findings"] for s in sites)
agg_rules = sum(s["rules_findings"] for s in sites)
agg_opencv = sum(s["opencv_findings"] for s in sites)
agg_backend = sum(s["backend_only_findings"] for s in sites)
agg_full = agg_backend + agg_opencv
n_sites = len(sites)
def sites_with(key):
    return sum(1 for s in sites if s[key] > 0)
ablation_rows = [
    ["component","tier","total_detections","sites_with_detections","pct_of_sites","pct_of_backend_only","backend_only"],
    ["Text NLP","Stage 1 (Backend)",agg_text, sites_with("text_findings"), f"{(sites_with('text_findings')/n_sites)*100:.1f}", f"{(agg_text/agg_backend)*100:.1f}" if agg_backend else "0.0", "yes"],
    ["UI / Structural","Stage 2 (Backend)",agg_ui, sites_with("ui_findings"), f"{(sites_with('ui_findings')/n_sites)*100:.1f}", f"{(agg_ui/agg_backend)*100:.1f}" if agg_backend else "0.0", "yes"],
    ["DOM Pricing Rules","Stage 2 (Backend)",agg_rules, sites_with("rules_findings"), f"{(sites_with('rules_findings')/n_sites)*100:.1f}", f"{(agg_rules/agg_backend)*100:.1f}" if agg_backend else "0.0", "yes"],
    ["OpenCV Visual","Stage 3 (Frontend/Visual — EXCLUDED)",agg_opencv, sites_with("opencv_findings"), f"{(sites_with('opencv_findings')/n_sites)*100:.1f}", "0.0", "no"],
    ["Backend-Only Total (Text+UI+Rules)","—",agg_backend, n_sites, "100.0", "100.0", "yes"],
    ["Full Hybrid (all components incl. OpenCV)","—",agg_full, n_sites, "100.0", f"{(agg_full/agg_backend)*100:.1f}" if agg_backend else "0.0", "no"],
]
with open(ablation_path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerows(ablation_rows)

live_sites = [s for s in sites if str(s["status"]).upper() == "LIVE"]
blocked_sites = [s for s in sites if str(s["status"]).upper() != "LIVE"]
total_findings = sum(s["findings"] or 0 for s in live_sites)
valid_risks = [s["risk_score"] for s in live_sites if s["risk_score"] is not None]
mean_risk = round(sum(valid_risks)/len(valid_risks), 2) if valid_risks else None

lines = []
lines.append("# LIVE 20 WEBSITE REPORT V2 (Backend-Only)")
lines.append("")
lines.append("## Executive Summary")
lines.append("")
lines.append(f"- Total sites evaluated: {n_sites}")
lines.append(f"- Live sites: {len(live_sites)}")
lines.append(f"- Blocked / unreachable sites: {len(blocked_sites)}")
lines.append(f"- Total unique findings (live sites): {total_findings}")
lines.append(f"- Mean risk score (live sites): {mean_risk}")
lines.append(f"- Backend-only components: Text NLP, UI/Structural, DOM Pricing Rules")
lines.append(f"- Excluded component: OpenCV Visual (frontend/visual rendering — not backend-only)")
lines.append("")
lines.append("## Methodology")
lines.append("")
lines.append("- Results are sourced exclusively from the backend pipeline output in `datasets/evaluation/live_20_sites/*.json`.")
lines.append("- **Backend-only results**: component counts aggregate Text NLP (stage_1_text), UI/Structural (stage_2_ui), and DOM Pricing Rules. OpenCV Visual (screenshot/rendering-based) is excluded as it is a frontend/visual signal.")
lines.append("- `findings` = unique deduplicated findings; component fields (`text_findings`, `ui_findings`, `rules_findings`, `opencv_findings`) = raw per-component detection counts (may overlap).")
lines.append("- `backend_only_findings` = text_findings + ui_findings + rules_findings.")
lines.append("- Top 5 findings per site are taken from the pipeline's `top_findings` (ranked by confidence/severity).")
lines.append("- Risk score: 0–100, higher = more dark-pattern risk. Blocked sites have no score.")
lines.append("")

lines.append("## Per-Site Results")
lines.append("")
lines.append("| # | Site | Class | Status | Risk Score | Findings | Text | UI | Rules | OpenCV | Backend-Only |")
lines.append("|---|------|-------|--------|------------|----------|------|----|-------|--------|--------------|")
for s in sites:
    rs = s["risk_score"] if s["risk_score"] is not None else "—"
    lines.append(f"| {s['index']} | {s['site']} | {s['class']} | {s['status']} | {rs} | {s['findings']} | {s['text_findings']} | {s['ui_findings']} | {s['rules_findings']} | {s['opencv_findings']} | {s['backend_only_findings']} |")
lines.append("")

lines.append("## Per-Site Findings — Top 5 (Live Sites)")
lines.append("")
for s in live_sites:
    lines.append(f"### {s['index']}. {s['site']} — risk {s['risk_score']}, {s['findings']} findings")
    lines.append(f"- URL: {s['url']}")
    lines.append(f"- Components: text={s['text_findings']}, ui={s['ui_findings']}, rules={s['rules_findings']}, opencv={s['opencv_findings']} (backend-only={s['backend_only_findings']})")
    if s["top5"]:
        lines.append("| # | Finding ID | Pattern Category | Title | Severity | Confidence | Detector/Stage |")
        lines.append("|---|------------|------------------|-------|----------|------------|----------------|")
        for i, tf in enumerate(s["top5"], 1):
            title = (tf["title"] or "").replace("|", "\\|")
            cat = tf["pattern_category"] or "—"
            lines.append(f"| {i} | {tf['finding_id']} | {cat} | {title} | {tf['severity'] or '—'} | {tf['confidence'] if tf['confidence'] is not None else '—'} | {tf['detector'] or '—'} ({tf['stage'] or '—'}) |")
    else:
        lines.append("- No findings detected.")
    lines.append("")

lines.append("## Top 5 Findings Overall (All Sites)")
lines.append("")
ranked = sorted(all_top_findings, key=lambda r: (-sev_rank(r["severity"]), -(r["confidence"] or 0)))[:5]
lines.append("| # | Site | Pattern Category | Title | Severity | Confidence | Detector/Stage |")
lines.append("|---|------|------------------|-------|----------|------------|----------------|")
for i, r in enumerate(ranked, 1):
    title = (r["title"] or "").replace("|", "\\|")
    lines.append(f"| {i} | {r['site']} | {r['pattern_category'] or '—'} | {title} | {r['severity'] or '—'} | {r['confidence'] if r['confidence'] is not None else '—'} | {r['detector'] or '—'} ({r['stage'] or '—'}) |")
lines.append("")

lines.append("## Outputs")
lines.append("")
lines.append("- `live_20_sites_detailed.csv` — per-site raw metrics and component counts (backend-only).")
lines.append("- `component_ablation_v3.csv` — per-component detection contribution; OpenCV Visual flagged as excluded from backend-only.")

report_path = out_dir + "/LIVE_20_WEBSITE_REPORT_V2.md"
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("Sites processed:", n_sites)
print("Live:", len(live_sites), "Blocked:", len(blocked_sites))
print("Total findings:", total_findings, "Mean risk:", mean_risk)
print("Agg text/ui/rules/opencv/backend:", agg_text, agg_ui, agg_rules, agg_opencv, agg_backend)
print("Wrote:", report_path)
print("Wrote:", detailed_path)
print("Wrote:", ablation_path)
