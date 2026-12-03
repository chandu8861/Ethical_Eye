"""
Unit tests for Ethical Eye inference engine, evidence fusion, and risk scoring.
"""
import pytest
from ml.inference import inference_engine

def test_inference_engine_models_loaded():
    assert inference_engine.text_binary_clf is not None, "Text binary model should be loaded"
    assert inference_engine.text_vectorizer is not None, "TF-IDF vectorizer should be loaded"
    assert inference_engine.ui_binary_clf is not None, "UI binary model should be loaded"

def test_predict_text_deceptive():
    res = inference_engine.predict_text("FLASH SALE! Only 2 items left at this price, buy now before timer expires!")
    assert "is_deceptive" in res
    assert "confidence" in res
    assert "category" in res
    assert res["is_deceptive"] == 1
    assert res["confidence"] > 0.5

def test_predict_text_benign():
    res = inference_engine.predict_text("Pillowcases and cotton shams in various sizes.")
    assert res["is_deceptive"] == 0
    assert res["category"] == "non_deceptive"

def test_predict_ui_element():
    elem = {
        "tag_name": "button",
        "text": "Claim discount now",
        "width": 120.0,
        "height": 40.0,
        "font_size": 16.0,
        "contrast_ratio": 12.0
    }
    res = inference_engine.predict_ui_element(elem)
    assert "is_deceptive" in res
    assert "confidence" in res
    assert "category" in res

def test_evidence_fusion_combines_signals():
    elements = [
        {
            "selector": "#countdown-banner",
            "tag_name": "div",
            "text": "Deal expires in 03:45 remaining!",
            "width": 300.0,
            "height": 50.0,
            "font_size": 14.0,
            "contrast_ratio": 8.0
        },
        {
            "selector": "#shame-link",
            "tag_name": "a",
            "text": "No thanks, I hate saving money",
            "width": 120.0,
            "height": 20.0,
            "font_size": 12.0,
            "contrast_ratio": 7.0
        }
    ]
    findings = inference_engine.fuse_evidence(elements)
    assert len(findings) >= 2
    for f in findings:
        assert "finding_id" in f
        assert "pattern_category" in f
        assert "confidence" in f
        assert "severity" in f
        assert "suggested_action" in f
        assert len(f["evidence"]) > 0

def test_calculate_page_risk_empty():
    res = inference_engine.calculate_page_risk([])
    assert res["risk_score"] == 0.0
    assert res["risk_level"] == "low"
    assert res["indicator_color"] == "green"

def test_calculate_page_risk_high():
    findings = [
        {"severity": "high", "confidence": 0.95, "pattern_category": "confirmshaming"},
        {"severity": "high", "confidence": 0.90, "pattern_category": "obstruction"},
        {"severity": "medium", "confidence": 0.85, "pattern_category": "false_urgency"}
    ]
    res = inference_engine.calculate_page_risk(findings)
    assert res["risk_score"] > 65.0
    assert res["risk_level"] == "high"
    assert res["indicator_color"] == "red"

def test_analyze_page_end_to_end():
    page = {
        "origin": "https://deceptive-store.com",
        "title": "Checkout",
        "elements": [
            {
                "selector": "#opt-in",
                "tag_name": "input",
                "type": "checkbox",
                "checked": True,
                "required": False,
                "text": "Subscribe to marketing promotions and partner offers",
                "width": 16.0,
                "height": 16.0,
                "font_size": 12.0,
                "contrast_ratio": 10.0
            }
        ]
    }
    result = inference_engine.analyze_page(page)
    assert result["website_origin"] == "https://deceptive-store.com"
    assert result["findings_count"] >= 1
    assert result["model_version"] in ["1.0.0", "2.0.0", "3.0.0"]
    assert "stages" in result
    assert result["stages"]["stage_1_text"] is not None
    assert result["stages"]["stage_2_ui"] is not None
