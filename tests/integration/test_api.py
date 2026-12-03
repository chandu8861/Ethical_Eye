"""
Integration tests for Ethical Eye FastAPI endpoints using TestClient.
"""
import pytest
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)

def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "Ethical Eye Detection Backend"
    assert data["status"] == "online"

def test_health_endpoint():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["models_ready"] is True
    assert "active_models" in data

def test_scan_endpoint_clean_page():
    payload = {
        "origin": "https://clean-example.org",
        "title": "Clean Page",
        "elements": [
            {
                "selector": "#heading",
                "tag_name": "h1",
                "text": "Welcome to our educational blog",
                "width": 400.0,
                "height": 50.0,
                "font_size": 24.0,
                "contrast_ratio": 15.0
            }
        ]
    }
    response = client.post("/api/v1/scan", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["website_origin"] == "https://clean-example.org"
    assert data["risk_score"] == 0.0
    assert data["risk_level"] == "low"
    assert data["indicator_color"] == "green"
    assert data["findings_count"] == 0

def test_scan_endpoint_deceptive_page():
    payload = {
        "origin": "https://tricky-shop.com",
        "title": "Super Deals",
        "elements": [
            {
                "selector": "#timer-block",
                "tag_name": "div",
                "class_name": "countdown-timer",
                "text": "Offer ends in 02:45 remaining!",
                "width": 250.0,
                "height": 40.0,
                "font_size": 16.0,
                "contrast_ratio": 10.0
            },
            {
                "selector": "#shame-btn",
                "tag_name": "a",
                "text": "No thanks, I prefer to pay full price",
                "width": 150.0,
                "height": 30.0,
                "font_size": 12.0,
                "contrast_ratio": 6.0
            }
        ]
    }
    response = client.post("/api/v1/scan", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["website_origin"] == "https://tricky-shop.com"
    assert data["findings_count"] >= 2
    assert data["risk_score"] > 25.0
    assert len(data["findings"]) >= 2
    
    first_finding = data["findings"][0]
    assert "finding_id" in first_finding
    assert "pattern_category" in first_finding
    assert "evidence" in first_finding
    assert "suggested_action" in first_finding

def test_history_and_stats_endpoints():
    hist_resp = client.get("/api/v1/history?limit=10")
    assert hist_resp.status_code == 200
    hist = hist_resp.json()
    assert isinstance(hist, list)
    assert len(hist) >= 1
    
    stats_resp = client.get("/api/v1/stats")
    assert stats_resp.status_code == 200
    stats = stats_resp.json()
    assert stats["total_scans"] >= 1
    assert stats["websites_analyzed"] >= 1

def test_feedback_endpoint():
    hist = client.get("/api/v1/history?limit=5").json()
    finding_id = None
    for scan in hist:
        if scan.get("findings"):
            finding_id = scan["findings"][0]["finding_id"]
            break
            
    if finding_id:
        fb_payload = {
            "finding_id": finding_id,
            "feedback_status": "false_positive",
            "notes": "Verified by tester"
        }
        fb_resp = client.post("/api/v1/feedback", json=fb_payload)
        assert fb_resp.status_code == 200
        assert fb_resp.json()["feedback_status"] == "false_positive"

def test_scan_multimodal_endpoint():
    payload = {
        "origin": "https://multimodal-test.com",
        "title": "Shop with Countdown",
        "elements": [
            {
                "selector": "#promo-banner",
                "tag_name": "div",
                "text": "Offer ends in 02:45 remaining!",
                "width": 300.0,
                "height": 50.0,
                "contrast_ratio": 7.5
            }
        ],
        "screenshot": None,
        "mode": "balanced"
    }
    resp = client.post("/api/v1/scan_multimodal", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["website_origin"] == "https://multimodal-test.com"
    assert "multimodal_report" in data
    assert data["multimodal_report"] is not None

def test_scan_operating_modes():
    payload_hp = {
        "origin": "https://test-mode.com",
        "title": "Strict Mode Check",
        "elements": [
            {
                "selector": "#btn-test",
                "tag_name": "button",
                "text": "Click here to continue",
                "width": 100.0,
                "height": 30.0,
                "contrast_ratio": 5.0
            }
        ],
        "mode": "high_precision"
    }
    resp_hp = client.post("/api/v1/scan", json=payload_hp)
    assert resp_hp.status_code == 200
    assert resp_hp.json()["operating_mode"] == "high_precision"

def test_scan_multistage_and_ad_detection():
    payload = {
        "origin": "https://ad-heavy-site.com",
        "title": "Ad Heavy Page",
        "elements": [
            {
                "selector": "ins.adsbygoogle",
                "tag_name": "ins",
                "class_name": "adsbygoogle",
                "text": "Sponsored Advertisement",
                "width": 300.0,
                "height": 250.0,
                "font_size": 12.0,
                "contrast_ratio": 8.0
            },
            {
                "selector": "#download-btn",
                "tag_name": "a",
                "class_name": "btn fake-download",
                "text": "Download Now (Ad)",
                "width": 180.0,
                "height": 45.0,
                "font_size": 14.0,
                "contrast_ratio": 9.0
            }
        ],
        "text_blocks": [
            {
                "selector": "p.urgency-text",
                "tag_name": "p",
                "text": "Hurry up! Almost gone! Only 2 items left in stock today!",
                "context": "body"
            }
        ]
    }
    resp = client.post("/api/v1/scan", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "stages" in data
    assert data["stages"] is not None
    assert "stage_1_text" in data["stages"]
    assert "stage_2_ui" in data["stages"]
    assert "stage_3_visual" in data["stages"]
    assert data["stages"]["stage_2_ui"]["findings_count"] >= 1
    
    # Verify rich explanation details are provided
    for finding in data["findings"]:
        if finding.get("explanation_details"):
            assert "what_detected" in finding["explanation_details"]
            assert "why_flagged" in finding["explanation_details"]
            assert "category_definition" in finding["explanation_details"]
            assert "consumer_advisory" in finding["explanation_details"]

