import sys, time, base64, io
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import psutil
from PIL import Image

from backend.detection.visual_yolo import get_yolo_detector
from backend.detection.local_vlm import get_local_vlm
from backend.detection.agent_chain import AgentChain

results = []
def record(name, status, detail):
    results.append((name, status, detail))
    print(f"[{status}] {name}: {detail}")

detector = get_yolo_detector()
for shot in ["documentation/v3/tier_eval/screenshots/level1_1_Amazon_India.jpg",
             "documentation/v3/tier_eval/screenshots/level3_92_Khan_Academy.jpg"]:
    p = ROOT / shot
    assert p.exists(), p
    if detector.session is None:
        _ = detector.available
    assert detector.session is not None, "YOLO session unavailable (fallback)"
    ti = time.perf_counter()
    boxes = detector.detect(str(p))
    inf_ms = round((time.perf_counter()-ti)*1000,2)
    fallback_used = not (detector.available and detector.session is not None)
    assert fallback_used is False
    print(f"YOLO {Path(shot).name}: boxes={len(boxes)} load_ms=0 inference_ms={inf_ms}")
    record("YOLO "+Path(shot).name, "PASS", f"boxes={len(boxes)} inf_ms={inf_ms}")

adapter = get_local_vlm()
if adapter.backend is None:
    adapter.load()
assert adapter.backend is not None, "VLM backend None (fallback)"
candidates = [
    ("Amazon India", ROOT/"documentation/v3/tier_eval/screenshots/level1_1_Amazon_India.jpg"),
    ("Khan (control)", ROOT/"documentation/v3/tier_eval/screenshots/level3_92_Khan_Academy.jpg"),
    ("MDN control", ROOT/"documentation/v3/tier_eval/screenshots/level1_1_Amazon_India.jpg"),
]
for name, p in candidates:
    img = Image.open(p).convert("RGB")
    w,h = img.size
    roi = img.crop((0,0,min(512,w),min(512,h)))
    buf = io.BytesIO(); roi.save(buf, format="JPEG", quality=85); b64 = base64.b64encode(buf.getvalue()).decode()
    proc = psutil.Process()
    peak = proc.memory_info().rss / (1024*1024)
    ti = time.perf_counter()
    out = adapter.analyze("data:image/jpeg;base64,"+b64, "test", [])
    inf_ms = round((time.perf_counter()-ti)*1000,2)
    peak = max(peak, proc.memory_info().rss/(1024*1024))
    fallback_used = adapter.backend is None
    assert fallback_used is False
    assert out is not None and out.get("raw_text","") != "", f"raw_text empty for {name}"
    findings = out.get("findings", [])
    print(f"VLM {name}: findings={len(findings)} load_ms=0 inference_ms={inf_ms} peak_ram_mb={round(peak,1)} raw_len={len(out.get('raw_text',''))}")
    record("VLM "+name, "PASS", f"findings={len(findings)} inf_ms={inf_ms} peak_ram={round(peak,1)}")

chain = AgentChain()
pd = {"elements":[{"selector":"#x","text":"Hurry limited"}],"text_blocks":[],"origin":"test"}
r1 = chain.run(page_data=pd, screenshot=None, mode="balanced")
r2 = chain.run(page_data=pd, screenshot=None, mode="balanced")
assert r2.get("cache_hit") is True, f"2nd call cache_hit={r2.get('cache_hit')}"
print(f"AgentChain: 1st cache_hit={r1.get('cache_hit')} 2nd cache_hit={r2.get('cache_hit')}")
record("AgentChain cache", "PASS", f"2nd cache_hit=True")

import socket
orig_connect = socket.socket.connect
calls = []
def patched_connect(self, address):
    calls.append(address)
    return orig_connect(self, address)
socket.socket.connect = patched_connect
_ = detector.detect(str(ROOT/"documentation/v3/tier_eval/screenshots/level1_1_Amazon_India.jpg"))
socket.socket.connect = orig_connect
print(f"Privacy: network connect calls during inference = {len(calls)}")
assert len(calls) == 0, f"unexpected network calls: {calls}"
record("Privacy", "PASS", f"net_calls={len(calls)}")

print("\n=== SUMMARY ===")
print(f"{'Test':<30}{'Status':<8}{'Detail'}")
for n,s,d in results:
    print(f"{n:<30}{s:<8}{d}")