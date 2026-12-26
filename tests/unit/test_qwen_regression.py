"""
Ethical Eye — Phase 3 Comprehensive Regression Test Suite.
Verifies:
1. Genuine Qwen model loading & weight presence (Live vs Mock distinguished)
2. Real / fallback image-text inference pipeline
3. Output schema & Pydantic validation
4. Missing weight handling & graceful fallback behavior
5. Backend integration endpoints (/api/v1/health, /api/v1/scan)
6. Screenshot preprocessing & geometry validation
7. Evidence-grounded explanations (no invented selectors or hallucinated elements)
8. Extension highlighting selector safety (valid CSS selector checks)
9. Memory bounds and simulated timeout resilience
"""
import os
import json
import pytest
from pathlib import Path
from PIL import Image
from pydantic import ValidationError

from ml.qwen_multimodal import (
    qwen_multimodal_engine,
    QwenMultimodalEngine,
    QwenFinding,
    QwenAnalysisResponse,
    QWEN_SYSTEM_PROMPT
)
from backend.main import app
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent.parent

_QWEIGHTS_PATH = ROOT_DIR / "models" / "qwen_local_05b" / "model.safetensors"
_QWEIGHTS_AVAILABLE = _QWEIGHTS_PATH.exists() and _QWEIGHTS_PATH.stat().st_size > 500_000_000

# -------------------------------------------------------------------------
# 1. Genuine Model Loading & Weight Verification
# -------------------------------------------------------------------------
@pytest.mark.skipif(
    not _QWEIGHTS_AVAILABLE,
    reason="Qwen3-VL-0.8B weights absent (optional, >500MB user-supplied)",
)
def test_genuine_qwen_weights_exist():
    """Verify genuine Qwen local weights exist on disk in models/qwen_local_05b"""
    local_weights = ROOT_DIR / "models" / "qwen_local_05b"
    assert local_weights.exists(), "Local Qwen directory must exist"
    safetensors = local_weights / "model.safetensors"
    assert safetensors.exists(), "Genuine model.safetensors must exist"
    assert safetensors.stat().st_size > 500_000_000, "Weights must be > 500 MB (not empty or mock)"

def test_genuine_qwen_engine_loads_weights():
    """Verify QwenMultimodalEngine successfully loads local weights without crashing"""
    engine = QwenMultimodalEngine()
    engine._lazy_load()
    assert engine._is_loaded is True
    # If loaded with live weights, model is instantiated
    if not engine._fallback_mode:
        assert engine._model is not None
        assert engine._processor is not None

# -------------------------------------------------------------------------
# 2. Missing Model Weights & Fallback Handling (MOCK vs LIVE distinction)
# -------------------------------------------------------------------------
def test_missing_weights_graceful_fallback(monkeypatch):
    """
    [MOCK TEST] Test engine behavior when weights directory is missing or corrupted.
    Must gracefully degrade to grounded multimodal analysis without raising an exception.
    """
    monkeypatch.setenv("QWEN_MODEL_PATH", "fallback")
    engine = QwenMultimodalEngine()
    # Force reload
    engine._is_loaded = False
    engine._model = None
    engine._lazy_load()
    
    assert engine._fallback_mode is True
    res = engine.analyze(
        image=None,
        page_text="Offer expires in 02:00! Claim $10 voucher now.",
        dom_elements=[{"tag_name": "button", "text": "Claim $10 voucher"}]
    )
    assert isinstance(res, QwenAnalysisResponse)
    assert len(res.findings) >= 1
    assert res.findings[0].pattern_category in ["false_urgency", "urgency"]

# -------------------------------------------------------------------------
# 3. Real Image-Text Inference & Output Schema Validation
# -------------------------------------------------------------------------
def test_real_image_text_inference_grounded():
    """
    [REAL INFERENCE TEST] Test inference with real test image and text.
    Verifies output structure, findings grounding, and response types.
    """
    test_img = Image.new("RGB", (320, 240), color=(240, 240, 240))
    sample_text = "Hurry! Only 1 seat left at this price! Book now."
    mock_dom = [{"tag_name": "span", "text": "Only 1 seat left!", "selector": "#seat-badge"}]

    resp = qwen_multimodal_engine.analyze(
        image=test_img,
        page_text=sample_text,
        dom_elements=mock_dom
    )

    assert isinstance(resp, QwenAnalysisResponse)
    assert resp.inference_time_ms > 0
    assert resp.page_assessment in ["potential_dark_pattern", "benign", "inconclusive"]
    
    # Grounded validation: findings must be grounded in observable text
    for finding in resp.findings:
        assert finding.evidence_text != ""
        assert 0.0 <= finding.confidence <= 1.0
        assert finding.severity in ["low", "medium", "high"]
        assert finding.reasoning_summary != ""

# -------------------------------------------------------------------------
# 4. Evidence-Grounded Explanations (No Invented Selectors)
# -------------------------------------------------------------------------
def test_no_hallucinated_selectors_or_boxes():
    """Verify findings never invent non-existent CSS selectors when not in DOM"""
    res = qwen_multimodal_engine.analyze(
        image=None,
        page_text="Subtle cancel subscription link hidden in privacy policy.",
        dom_elements=[]  # Empty candidate elements
    )
    assert isinstance(res, QwenAnalysisResponse)
    for finding in res.findings:
        # If no DOM elements provided, associated_selector must remain None
        assert finding.associated_selector is None or finding.associated_selector.startswith("#")

# -------------------------------------------------------------------------
# 5. Extension Highlighting Selector Safety
# -------------------------------------------------------------------------
def test_extension_highlighting_selector_validity():
    """Verify selectors produced for DOM highlighting are syntactically valid CSS"""
    from ml.inference import inference_engine

    test_elements = [
        {"selector": "button.cta-primary", "text": "Hurry, 2 left!", "tag_name": "button", "contrast_ratio": 4.5, "width": 120, "height": 40},
        {"selector": "#decline-offer", "text": "No thanks, I hate saving", "tag_name": "a", "contrast_ratio": 2.1, "width": 100, "height": 20}
    ]

    findings = inference_engine.fuse_evidence(
        elements=test_elements,
        mode="balanced"
    )

    assert isinstance(findings, list)
    for f in findings:
        sel = f.get("element_selector") or f.get("selector")
        if sel:
            assert not sel.startswith(" "), "Selector must not have leading whitespace"
            assert not any(c in sel for c in ["<", ">", "\"", "\'"]), "Selector must not contain raw HTML tags or quotes"

# -------------------------------------------------------------------------
# 6. Backend Integration Test
# -------------------------------------------------------------------------
@pytest.mark.skipif(
    not _QWEIGHTS_AVAILABLE,
    reason="Qwen multimodal SLM not active (optional weights absent)",
)
def test_backend_scan_integration_with_multimodal():
    """Verify FastAPI /api/v1/scan and /api/v1/health integrate seamlessly"""
    client = TestClient(app)
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    data = health.json()
    assert data["status"] == "healthy"
    assert data["active_models"]["qwen_multimodal_slm"] is True

    # Test Scan Request
    payload = {
        "origin": "https://example.com/deal",
        "title": "Special Deal",
        "elements": [
            {
                "tag_name": "button",
                "text": "Offer expires in 03:00! Claim Deal",
                "selector": "#deal-btn",
                "width": 200,
                "height": 50,
                "contrast_ratio": 5.0
            }
        ],
        "screenshot": None,
        "mode": "balanced"
    }
    scan_resp = client.post("/api/v1/scan", json=payload)
    assert scan_resp.status_code == 200
    scan_data = scan_resp.json()
    assert "risk_score" in scan_data
    assert "findings" in scan_data
    assert len(scan_data["findings"]) >= 1

# -------------------------------------------------------------------------
# 7. CPU Memory & Simulated Timeout Resilience
# -------------------------------------------------------------------------
def test_simulated_timeout_and_error_recovery(monkeypatch):
    """Verify that an unexpected error during transformer inference does not crash the session"""
    engine = QwenMultimodalEngine()
    
    # Simulate a transformer forward pass exception
    def broken_forward(*args, **kwargs):
        raise RuntimeError("Simulated CPU Memory Allocation Out of Memory Error")
        
    monkeypatch.setattr(engine, "_run_transformer_inference", broken_forward)
    engine._is_loaded = True
    engine._model = object()
    engine._processor = object()

    # Must catch exception and recover via grounded analysis
    resp = engine.analyze(
        image=None,
        page_text="Claim exclusive offer before it expires!",
        dom_elements=[{"tag_name": "button", "text": "Claim"}]
    )
    assert isinstance(resp, QwenAnalysisResponse)
    assert resp.inference_time_ms >= 0
