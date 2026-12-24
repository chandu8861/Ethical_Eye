import json, time, base64, io
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT))

from backend.detection.rules import ALL_RULES, run_rule_detection
from ml.inference import inference_engine
from backend.detection.visual_opencv import analyze_screenshot
from backend.detection.visual_yolo import get_yolo_detector
yolo_detector = get_yolo_detector()
from backend.detection.local_vlm import get_local_vlm
local_vlm_adapter = get_local_vlm()
from backend.detection.summarizer import build_summary
from ml.qwen_multimodal import qwen_multimodal_engine
from backend.detection.agent_chain import AgentChain

print("=== LOCAL MODEL SELF-TEST ===")

# Rules
t=time.perf_counter()
rf = run_rule_detection([{"selector":"#x","tag_name":"input","type":"checkbox","checked":True,"text":"Subscribe to marketing"}])
print("Rules: count", len(ALL_RULES), "fired", len(rf), "ms", round((time.perf_counter()-t)*1000,2))

# Text ML
t=time.perf_counter()
txt = inference_engine.predict_text("FLASH SALE! Only 2 items left, buy now before timer expires!")
print("Text ML:", txt, "ms", round((time.perf_counter()-t)*1000,2))

# UI ML
t=time.perf_counter()
ui = inference_engine.predict_ui_element({"selector":"#b","tag_name":"button","text":"Buy Now","width":100,"height":40,"contrast_ratio":8.0})
print("UI ML:", ui, "ms", round((time.perf_counter()-t)*1000,2))

# OpenCV
img = Image.new("RGB",(320,240),color=(255,0,0))
buf=io.BytesIO(); img.save(buf,format="JPEG",quality=75); b64=base64.b64encode(buf.getvalue()).decode()
t=time.perf_counter()
ocv = analyze_screenshot("data:image/jpeg;base64,"+b64, elements=[{"selector":"#b","text":"Buy","width":100,"height":40,"contrast_ratio":2.0}])
print("OpenCV:", len(ocv), "findings", "ms", round((time.perf_counter()-t)*1000,2))
for f in ocv: print("  ", f.get("pattern_category"), f.get("title"))

# YOLO
print("YOLO available:", yolo_detector.available, "path:", yolo_detector.model_path)
if yolo_detector.available:
    t=time.perf_counter()
    yd = yolo_detector.analyze("data:image/jpeg;base64,"+b64)
    print("YOLO findings:", len(yd), "ms", round((time.perf_counter()-t)*1000,2))
else:
    print("YOLO: FALLBACK / not downloaded")

# Local VLM
print("Local VLM available:", local_vlm_adapter.is_available())
if local_vlm_adapter.is_available():
    t=time.perf_counter()
    out = local_vlm_adapter.analyze(b64, "test", [])
    print("Local VLM output:", out, "ms", round((time.perf_counter()-t)*1000,2))
else:
    print("Local VLM: FALLBACK / not downloaded")

# Qwen local text
t=time.perf_counter()
qr = qwen_multimodal_engine.analyze(image=None, page_text="Hurry! Only 2 left!", dom_elements=[])
print("Qwen local text:", qr.findings[:1], "ms", round((time.perf_counter()-t)*1000,2))

# Summarizer
s = build_summary([{"pattern_category":"false_urgency","severity":"medium","confidence":0.9,"evidence":[{"value":"timer"}]}], 50, "medium")
print("Summary:", s.get("executive_verdict"))

# Fusion/agent chain
chain = AgentChain()
res = chain.run(page_data={"elements":[{"selector":"#x","text":"Hurry limited"}],"text_blocks":[]}, screenshot=None, mode="balanced")
print("Agent chain cache_hit:", res.get("cache_hit"), "tokens:", res.get("token_count"))
res2 = chain.run(page_data={"elements":[{"selector":"#x","text":"Hurry limited"}],"text_blocks":[]}, screenshot=None, mode="balanced")
print("Agent chain repeat cache_hit:", res2.get("cache_hit"), "tokens:", res2.get("token_count"))
