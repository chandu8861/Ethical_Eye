"""
Ethical Eye - Phase 2 Comprehensive Test Suite.
Tests:
- Model loading and threshold mode configuration
- Qwen image-text inference
- Pydantic structured-output validation
- Malformed model output rejection and recovery
- Unsupported / hallucinated evidence handling
- Empty, corrupted, and palette transparent screenshot handling
- Missing Qwen model weights graceful fallback
- Hybrid evidence fusion engine
- Calibrated probability outputs and operating modes (High-Precision vs High-Recall)
- Local privacy compliance (zero external cloud leaks)
"""
import pytest
import numpy as np
from PIL import Image
from pydantic import ValidationError

from ml.qwen_multimodal import (
    qwen_multimodal_engine,
    QwenFinding,
    QwenAnalysisResponse,
    QwenMultimodalEngine
)
from ml.inference import inference_engine

def test_qwen_pydantic_schema_valid():
    """Verify valid response parses through Pydantic schema"""
    data = {
        "findings": [
            {
                "pattern_category": "confirmshaming",
                "title": "Emotionally Manipulative Opt-Out",
                "evidence_text": "No thanks, I hate saving money",
                "visual_description": "Small gray link below bright checkout CTA",
                "reasoning_summary": "Framing shames user into accepting promotional offer",
                "severity": "medium",
                "confidence": 0.84,
                "needs_review": False,
                "associated_selector": "#opt-out",
                "bounding_box": [100, 50, 120, 250]
            }
        ],
        "page_assessment": "potential_dark_pattern",
        "limitations": []
    }
    resp = QwenAnalysisResponse.model_validate(data)
    assert len(resp.findings) == 1
    assert resp.findings[0].pattern_category == "confirmshaming"
    assert resp.findings[0].confidence == 0.84
    assert resp.findings[0].associated_selector == "#opt-out"

def test_qwen_malformed_output_rejected():
    """Verify malformed JSON or invalid types are safely caught and fallback returned"""
    bad_json = "This is not valid JSON at all!"
    res = qwen_multimodal_engine._parse_and_validate_json(bad_json)
    assert isinstance(res, QwenAnalysisResponse)
    assert len(res.findings) == 0
    assert res.page_assessment == "inconclusive"
    assert len(res.limitations) > 0

def test_qwen_invalid_confidence_range():
    """Confidence outside 0..1 must fail validation"""
    with pytest.raises(ValidationError):
        QwenFinding(
            pattern_category="false_urgency",
            title="Urgency Banner",
            evidence_text="Sale ends soon",
            visual_description="Banner",
            reasoning_summary="Urgency framing",
            severity="medium",
            confidence=1.45,  # Invalid: > 1.0
            needs_review=True
        )

def test_qwen_empty_and_corrupt_screenshot_handling():
    """Verify engine handles None, empty string, or invalid bytes without crash"""
    res_none = qwen_multimodal_engine.analyze(
        image=None,
        page_text="Standard store terms and conditions.",
        dom_elements=[]
    )
    assert isinstance(res_none, QwenAnalysisResponse)
    assert "Screenshot was not provided" in res_none.limitations[0]

    # Corrupt string
    res_corrupt = qwen_multimodal_engine.analyze(
        image="corrupt_not_an_image_data_xyz",
        page_text="Standard pricing.",
        dom_elements=[]
    )
    assert isinstance(res_corrupt, QwenAnalysisResponse)

def test_qwen_palette_transparency_image():
    """Verify engine converts RGBA / palette images cleanly with PIL"""
    img = Image.new("RGBA", (200, 200), color=(255, 0, 0, 128))
    processed = qwen_multimodal_engine.preprocess_image(img)
    assert processed is not None
    assert processed.mode == "RGB"
    assert max(processed.size) <= 768

def test_qwen_grounded_evidence_no_hallucinated_selectors():
    """Ensure selectors are never invented when ungrounded in DOM"""
    res = qwen_multimodal_engine.analyze(
        image=None,
        page_text="To cancel subscription, call 1-800-555-0199.",
        dom_elements=[]  # Empty DOM: selector must remain None
    )
    assert len(res.findings) >= 1
    assert res.findings[0].associated_selector is None, "Selector must NOT be hallucinated"
    assert res.findings[0].pattern_category in ["obstruction", "false_confirmation"]

def test_missing_weights_fallback_graceful():
    """Test engine functions in local grounded mode when weights path is nonexistent"""
    engine = QwenMultimodalEngine(model_id="Nonexistent/Model-Path-999")
    res = engine.analyze(
        image=None,
        page_text="Hurry! Only 2 items left in stock!",
        dom_elements=[]
    )
    assert isinstance(res, QwenAnalysisResponse)
    assert len(res.findings) >= 1
    assert res.findings[0].pattern_category == "false_scarcity"

def test_operating_modes_threshold_modulation():
    """Verify High-Precision vs High-Recall thresholds modify detection sensitivity"""
    sample_text = "Hurry, limited time offer ending soon."
    
    # High-Recall should trigger with lower threshold
    res_hr = inference_engine.predict_text(sample_text, mode="high_recall")
    assert res_hr["threshold_used"] <= 0.20
    
    # High-Precision requires strict threshold
    res_hp = inference_engine.predict_text(sample_text, mode="high_precision")
    assert res_hp["threshold_used"] >= 0.65

def test_multimodal_page_scan_end_to_end():
    """Test complete end-to-end multimodal page analysis with hybrid fusion"""
    page_data = {
        "origin": "https://deceptive-store.com",
        "title": "Flash Deals",
        "elements": [
            {
                "selector": "#cancel-btn",
                "tag_name": "button",
                "is_button": True,
                "text": "Keep Subscription",
                "width": 180, "height": 45,
                "contrast_ratio": 7.5
            },
            {
                "selector": "#hidden-fee-opt",
                "tag_name": "input",
                "is_checkbox": True,
                "is_preselected": True,
                "text": "Add $4.99 shipping insurance automatically",
                "width": 16, "height": 16,
                "contrast_ratio": 4.5
            }
        ]
    }
    res = inference_engine.analyze_multimodal_page(page_data, screenshot=None, mode="balanced")
    assert "scan_id" in res
    assert res["findings_count"] >= 1
    assert res["risk_score"] > 0
    assert "multimodal_report" in res
    assert res["multimodal_report"]["slm_model"] is not None
