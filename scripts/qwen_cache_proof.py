"""
Item D: Local Qwen 0.5B inference proof + agent_chain cache-hit proof.
"""
import json, time, os, sys, psutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["TRANSFORMERS_VERBOSITY"] = "error"

process = psutil.Process(os.getpid())
mem_before = process.memory_info().rss / (1024 * 1024)

from ml.qwen_multimodal import qwen_multimodal_engine

# First analyze call triggers lazy load - measure load + generation
load_t0 = time.perf_counter()
qwen_res1 = qwen_multimodal_engine.analyze(
    image=None,
    page_text="test dark pattern check",
    dom_elements=[],
    url="https://example.com",
)
load_ms = round((time.perf_counter() - load_t0) * 1000, 2)

mem_after = process.memory_info().rss / (1024 * 1024)
peak_ram_mb = round(mem_after - mem_before, 2)
model_loaded = qwen_multimodal_engine._is_loaded
is_genuine = getattr(qwen_res1, 'is_genuine_multimodal', False)
model_name = getattr(qwen_res1, 'model_name', 'unknown')

print(f"Qwen model loaded: {model_loaded}")
print(f"Genuine multimodal: {is_genuine}")
print(f"Model name: {model_name}")
print(f"Model load time (first analyze): {load_ms} ms")
print(f"Peak RAM increase: {peak_ram_mb} MB")

# ---- Collect 5 real flagged findings from different sites ----
sites_for_qwen = [
    ("1", "Amazon India"),
    ("2", "Flipkart"),
    ("5", "Booking.com"),
    ("13", "The Guardian"),
    ("17", "Hostinger Web Hosting Pricing"),
]

qwen_results = []
for idx, site_name in sites_for_qwen:
    json_path = ROOT / "datasets" / "evaluation" / "live_20_sites" / f"{idx}_{site_name.replace(' ', '_')}.json"
    if not json_path.exists():
        print(f"SKIP {site_name}: JSON not found")
        continue
    record = json.loads(json_path.read_text())
    findings = record.get("findings_list", [])
    if not findings:
        print(f"SKIP {site_name}: no findings")
        continue
    f = findings[0]
    print(f"\n=== {site_name} ===")
    print(f"Finding: {f.get('pattern_category')} | {f.get('title')}")
    ev = f.get('evidence', [{}])[0].get('value', '') if f.get('evidence') else ''
    print(f"Evidence: {ev[:100]}".encode('ascii', 'replace').decode())

    gen_t0 = time.perf_counter()
    try:
        qwen_res = qwen_multimodal_engine.analyze(
            image=None,
            page_text=f"Dark pattern check: {f.get('title', '')}. Evidence: {ev[:200]}. Category: {f.get('pattern_category','')}.",
            dom_elements=[],
            url=record["url"],
        )
        gen_ms = round((time.perf_counter() - gen_t0) * 1000, 2)
        explanation = qwen_res.grounded_explanation if hasattr(qwen_res, 'grounded_explanation') else str(qwen_res)
        print(f"Qwen generation latency: {gen_ms} ms")
        print(f"Qwen explanation: {explanation[:300]}".encode('ascii', 'replace').decode())
        qwen_results.append({
            "site": site_name,
            "finding": f.get("title"),
            "category": f.get("pattern_category"),
            "gen_latency_ms": gen_ms,
            "explanation": explanation[:300],
            "is_genuine_multimodal": getattr(qwen_res, 'is_genuine_multimodal', False),
            "model_name": getattr(qwen_res, 'model_name', 'unknown'),
        })
    except Exception as e:
        print(f"Qwen error on {site_name}: {e}")

# ---- Save Qwen proof ----
proof_dir = ROOT / "documentation" / "v3" / "final_eval"
proof_dir.mkdir(parents=True, exist_ok=True)
qwen_proof = {
    "model_loaded": model_loaded,
    "genuine_multimodal": is_genuine,
    "model_name": model_name,
    "model_path": str(ROOT / "models" / "qwen_local_05b"),
    "load_time_ms": load_ms,
    "peak_ram_mb": peak_ram_mb,
    "results": qwen_results,
}
(proof_dir / "qwen_05b_inference_proof.json").write_text(json.dumps(qwen_proof, indent=2))
print(f"\nQwen proof saved to {proof_dir / 'qwen_05b_inference_proof.json'}")

# ---- Agent chain cache-hit proof ----
from backend.detection.agent_chain import AgentChain
from backend.database.database import DB_PATH

# Use actual DOM elements from sweep (re-extract from saved JSON findings as element-like data)
json_path = ROOT / "datasets" / "evaluation" / "live_20_sites" / "1_Amazon_India.json"
record = json.loads(json_path.read_text())
# Build synthetic elements from findings for cache key consistency
elements = []
for f in record.get("findings_list", [])[:5]:
    elements.append({
        "selector": f.get("element_selector", ""),
        "text": f.get("title", ""),
        "tag_name": "span",
        "class_name": "",
    })
page_data = {
    "origin": record["url"],
    "title": record.get("site", ""),
    "elements": elements,
    "text_blocks": [],
}

chain = AgentChain(db_path=DB_PATH)

run1_t0 = time.perf_counter()
result1 = chain.run(page_data, mode="balanced")
run1_ms = round((time.perf_counter() - run1_t0) * 1000, 2)
print(f"\nAgent chain run 1: cache_hit={result1['cache_hit']}, tokens={result1['token_count']}, latency={run1_ms} ms, gate0_skip={result1['gate0']['skip']}")

run2_t0 = time.perf_counter()
result2 = chain.run(page_data, mode="balanced")
run2_ms = round((time.perf_counter() - run2_t0) * 1000, 2)
print(f"Agent chain run 2: cache_hit={result2['cache_hit']}, tokens={result2['token_count']}, latency={run2_ms} ms, gate0_skip={result2['gate0']['skip']}")

cache_proof = {
    "run1_cache_hit": result1["cache_hit"],
    "run1_token_count": result1["token_count"],
    "run1_latency_ms": run1_ms,
    "run1_gate0_skip": result1["gate0"]["skip"],
    "run2_cache_hit": result2["cache_hit"],
    "run2_token_count": result2["token_count"],
    "run2_latency_ms": run2_ms,
    "run2_gate0_skip": result2["gate0"]["skip"],
    "cache_hit_achieved": result2["cache_hit"] is True,
}
(proof_dir / "agent_chain_cache_proof.json").write_text(json.dumps(cache_proof, indent=2))
print(f"Agent chain cache proof saved to {proof_dir / 'agent_chain_cache_proof.json'}")
print(f"Cache HIT achieved: {cache_proof['cache_hit_achieved']}")
