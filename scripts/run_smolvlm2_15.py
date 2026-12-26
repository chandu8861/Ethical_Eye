import json, base64, time, os, psutil, urllib.request, sys
from pathlib import Path

ROOT = Path(r"C:\Users\chand\Projects\Ethical_Eye")
sys.path.insert(0, str(ROOT))
src = (ROOT / "scripts" / "run_3_tier_eval.py").read_text(encoding="utf-8")
ns = {"__file__": str(ROOT / "scripts" / "run_3_tier_eval.py")}
exec(compile(src, "r3", "exec"), ns)
build_matrix = ns["build_matrix"]

API = "http://127.0.0.1:8000"
SCR = ROOT / "documentation" / "v3" / "tier_eval" / "screenshots"
OUT = ROOT / "documentation" / "v3" / "smolvlm2_15_site_results.json"

# The VLM model loads in the BACKEND process, so peak RSS must be measured there.
def _backend_proc():
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cl = " ".join(p.info.get("cmdline") or [])
            if "uvicorn" in cl and "backend.main:app" in cl and "8000" in cl:
                return psutil.Process(p.info["pid"])
        except Exception:
            pass
    return None

_BE = _backend_proc()
_SCRIPT = psutil.Process()
def _rss_mb():
    proc = _BE if _BE is not None else _SCRIPT
    try:
        return proc.memory_info().rss / (1024 * 1024)
    except Exception:
        return 0.0

PEAK_RAM_MB = 0.0

matrix = build_matrix()
by_level = {"1": [], "2": [], "3": []}
for s in matrix:
    by_level[s["level"]].append(s)
sample = []
for lvl in ("1", "2", "3"):
    sample.extend(by_level[lvl][:5])

screens = sorted(os.listdir(SCR))

def find_shot(site):
    safe = site["name"].replace(" ", "_").replace("/", "_").replace(".", "")
    prefix = f"level{site['level']}_{site['idx']}_{safe}.jpg"
    p = SCR / prefix
    if p.exists():
        return p
    cands = [f for f in screens if f.startswith(f"level{site['level']}_")]
    if cands:
        return SCR / cands[0]
    return None

def post(payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(f"{API}/api/v1/scan_multimodal", data=data,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())

records = []
for site in sample:
    shot = find_shot(site)
    if shot is None:
        print("NO SHOT for", site["name"]); continue
    b64 = base64.b64encode(shot.read_bytes()).decode()
    payload = {
        "origin": site["url"],
        "title": site["name"],
        "elements": [], "text_blocks": [],
        "screenshot": "data:image/jpeg;base64," + b64,
        "mode": "balanced",
        "vision_model": "local_vlm",
        "cloud_opt_in": False,
    }
    ram_before = _rss_mb()
    t0 = time.time()
    resp = post(payload)
    elapsed = time.time() - t0
    ram_after = _rss_mb()
    peak_ram_mb = round(max(ram_before, ram_after), 1)
    PEAK_RAM_MB = max(PEAK_RAM_MB, peak_ram_mb)
    stages = resp.get("stages", {}) or {}
    s3 = stages.get("stage_3_visual", {}) or {}
    findings = resp.get("findings", []) or []
    mm = resp.get("multimodal_report", {}) or {}
    fallback_used = False
    engine_used = ""
    for f in findings:
        if f.get("fallback_used") is True:
            fallback_used = True
        if f.get("engine_used"):
            engine_used = f.get("engine_used")
    if not engine_used:
        engine_used = mm.get("slm_model", "")
    if "smolvlm" in str(engine_used).lower():
        engine_used = "smolvlm2-256m"
    inference_ms = s3.get("latency_ms")
    if inference_ms is None:
        inference_ms = mm.get("inference_time_ms")
    top_cat = findings[0].get("pattern_category") if findings else None
    snippet = ""
    if findings:
        ev = findings[0].get("evidence")
        snippet = str(ev)[:200] if ev else str(findings[0].get("description", ""))[:200]
    elif mm.get("raw_text"):
        snippet = str(mm.get("raw_text"))[:200]
    rec = {
        "idx": site["idx"],
        "level": site["level"],
        "name": site["name"],
        "url": site["url"],
        "screenshot": str(shot.name),
        "inference_ms": inference_ms,
        "peak_ram_mb": peak_ram_mb,
        "fallback_used": fallback_used,
        "engine_used": engine_used,
        "predicted_category": top_cat,
        "explanation_snippet": snippet,
        "cache_hit": None,
    }
    records.append(rec)
    print(f"[{site['idx']}] {site['name']}: fallback={fallback_used} engine={engine_used} ms={inference_ms} ram={rec['peak_ram_mb']}", flush=True)

cache_results = []
for site in (sample[0], sample[5]):
    shot = find_shot(site)
    b64 = base64.b64encode(shot.read_bytes()).decode()
    payload = {
        "origin": site["url"], "title": site["name"],
        "elements": [], "text_blocks": [],
        "screenshot": "data:image/jpeg;base64," + b64,
        "mode": "balanced", "vision_model": "local_vlm", "cloud_opt_in": False,
    }
    r1 = post(payload)
    r2 = post(payload)
    hit = r2.get("cache_hit")
    cache_results.append({"idx": site["idx"], "name": site["name"], "cache_hit": hit, "r2_keys": sorted(r2.keys())})
    print(f"CACHE {site['name']}: cache_hit={hit}", flush=True)

OUT.write_text(json.dumps({
    "records": records,
    "cache_verification": cache_results,
    "peak_ram_mb_backend": round(PEAK_RAM_MB, 1),
    "backend_pid": _BE.pid if _BE is not None else None,
}, indent=2, ensure_ascii=False), encoding="utf-8")

bad = [r for r in records if r["fallback_used"] is not False or r["engine_used"] != "smolvlm2-256m"]
print("\nTOTAL:", len(records))
print("FAILURES:", len(bad))
for r in bad:
    print("  FAIL:", r["idx"], r["name"], r["fallback_used"], r["engine_used"])
print("CACHE:", cache_results)
print("DONE")