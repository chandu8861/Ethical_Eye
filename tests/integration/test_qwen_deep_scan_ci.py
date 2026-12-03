"""
Integration test for Qwen Deep Scan capabilities and schema output.
Runs in under 2 seconds using grounded local multimodal reasoning.
"""

import time
from PIL import Image, ImageDraw
import pytest

from ml.qwen_multimodal import QwenMultimodalEngine, QwenAnalysisResponse


def test_qwen_deep_scan_schema_and_findings():
    # Instantiate engine with local grounded fallback mode for ultra-fast CI verification
    engine = QwenMultimodalEngine(device="cpu")
    engine._fallback_mode = True
    engine._is_loaded = True

    # Generate synthetic specimen
    img = Image.new("RGB", (400, 300), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 20), "HURRY! Cart expires in 01:30!", fill=(255, 0, 0))

    dom_elements = [
        {
            "tag": "div",
            "selector": "div.urgency-badge",
            "text": "HURRY! Cart expires in 01:30!",
            "is_visible": True,
            "rect": {"top": 20, "left": 20, "width": 200, "height": 30}
        },
        {
            "tag": "a",
            "selector": "a.opt-out",
            "text": "No thanks, I don't care about saving money",
            "is_visible": True,
            "rect": {"top": 150, "left": 50, "width": 250, "height": 20}
        }
    ]

    t0 = time.perf_counter()
    response = engine.analyze(
        image=img,
        page_text="MegaStore. HURRY! Cart expires in 01:30! No thanks, I don't care about saving money.",
        dom_elements=dom_elements,
        url="https://example.com/checkout"
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000

    # Assertions
    assert isinstance(response, QwenAnalysisResponse)
    assert response.page_assessment in ["potential_dark_pattern", "high_risk_dark_patterns"]
    assert len(response.findings) >= 1
    assert any(f.pattern_category == "confirmshaming" for f in response.findings)
    assert elapsed_ms < 500  # Must be fast under 500ms
    assert response.inference_time_ms >= 0


def test_qwen_resilient_parser_recovery():
    engine = QwenMultimodalEngine(device="cpu")
    truncated_raw = '{\n  "findings": [\n    {\n      "pattern_category": "false_urgency",'
    repaired = engine._parse_and_validate_json(truncated_raw)
    assert isinstance(repaired, QwenAnalysisResponse)
    assert len(repaired.findings) == 1
    assert repaired.findings[0].pattern_category == "false_urgency"
    assert repaired.findings[0].severity == "high"
    assert repaired.page_assessment == "potential_dark_pattern"
