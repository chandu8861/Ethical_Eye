"""
Unit and Integration Tests for NVIDIA Cloud Vision AI Integration in Ethical Eye.
Tests:
- Model alias resolution across the 3 selected NVIDIA NIM models + Local Qwen
- Grounded selector matching to ensure on-page highlights for visual findings
- API key status and configuration endpoints
- Seamless fallback to Local Qwen SLM when NVIDIA key is unconfigured
- Multimodal scan endpoint with vision_model routing
"""
import pytest
from fastapi.testclient import TestClient
from backend.main import app
from ml.nvidia_vision import nvidia_vision_engine, MODEL_ALIASES, AVAILABLE_MODELS
from ml.inference import inference_engine

client = TestClient(app)

def test_model_alias_resolution():
    """Verify alias mapping to exact NVIDIA NIM hosted endpoints"""
    assert nvidia_vision_engine.resolve_model("nvidia_llama_11b") == "meta/llama-3.2-11b-vision-instruct"
    assert nvidia_vision_engine.resolve_model("openrouter_gemma_26b") == "google/gemma-4-26b-a4b-it:free"
    assert nvidia_vision_engine.resolve_model("nvidia_nemotron_30b") == "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
    assert len(AVAILABLE_MODELS) >= 4

def test_grounded_selector_matching():
    """Verify visual findings are anchored to real DOM candidate selectors for page highlighting"""
    candidates = [
        {"selector": "#expiring-timer", "text": "Offer expires in 04:59", "tag_name": "div", "class_name": "timer-box"},
        {"selector": "#confirm-cancel-btn", "text": "No, I want to pay full price", "tag_name": "button", "class_name": "btn-link"},
        {"selector": "input#newsletter", "text": "Receive updates", "tag_name": "input", "type": "checkbox", "class_name": "checkbox"}
    ]

    # 1. Exact match
    sel1 = nvidia_vision_engine._ground_selector("#expiring-timer", "Offer expires in 04:59", "false_urgency", candidates)
    assert sel1 == "#expiring-timer"

    # 2. Text match when LLM returns null selector
    sel2 = nvidia_vision_engine._ground_selector(None, "I want to pay full price", "confirmshaming", candidates)
    assert sel2 == "#confirm-cancel-btn"

    # 3. Category match when text is missing
    sel3 = nvidia_vision_engine._ground_selector(None, "", "preselected_options", candidates)
    assert sel3 == "input#newsletter"

def test_nvidia_config_endpoint_get():
    """Verify /api/v1/config/nvidia returns status and available models"""
    response = client.get("/api/v1/config/nvidia")
    assert response.status_code == 200
    data = response.json()
    assert "is_configured" in data
    assert "active_model" in data
    assert "available_models" in data
    assert len(data["available_models"]) >= 4

def test_nvidia_config_endpoint_post_validation():
    """Verify invalid API key length is safely rejected"""
    response = client.post("/api/v1/config/nvidia", json={"api_key": "short"})
    assert response.status_code == 400

def test_multimodal_scan_with_vision_model_routing():
    """Verify scan_multimodal accepts vision_model and produces Stage 3 Visual output"""
    payload = {
        "origin": "https://example-shop.com",
        "title": "Shop Checkout",
        "elements": [
            {
                "selector": "#hurry-banner",
                "tag_name": "div",
                "text": "Only 1 item left in stock! 12 other customers viewing now.",
                "width": 300,
                "height": 40
            }
        ],
        "mode": "balanced",
        "vision_model": "local_qwen"
    }
    response = client.post("/api/v1/scan_multimodal", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "findings" in data
    assert "stages" in data
    assert "stage_3_visual" in data["stages"]
    assert data["stages"]["stage_3_visual"]["status"] == "completed"

def test_grounding_with_pre_flagged_signals():
    """Verify visual detector grounds to Stage 1/2 pre-flagged signals"""
    pre_flagged = [
        {"selector": "button.btn-opt-out", "category": "confirmshaming", "text": "No, I do not want 20% off"}
    ]
    # LLM returns generic or empty selector, but matches category/text from pre-flagged
    grounded = nvidia_vision_engine._ground_selector(
        raw_selector=None,
        evidence_text="No, I do not want 20% off",
        category="confirmshaming",
        dom_elements=[],
        pre_flagged_signals=pre_flagged
    )
    assert grounded == "button.btn-opt-out"

def test_conversational_description_parsed_as_benign():
    """Verify conversational text without JSON (e.g. general description of Flipkart) is safely parsed as benign"""
    conversational_snippet = (
        "The image shows a screenshot of the Flipkart website, which is an e-commerce platform. "
        "The website has a search bar at the top with various categories."
    )
    res = nvidia_vision_engine._clean_and_parse_json(conversational_snippet)
    assert res["page_assessment"] == "benign"
    assert len(res["findings"]) == 0
    assert "Flipkart" in res.get("summary", "")

def test_qwen_never_called_when_nvidia_selected(monkeypatch):
    """Verify Local Qwen SLM is NEVER invoked if an NVIDIA model is selected, even with 0 findings"""
    qwen_called = False
    def fake_qwen(*args, **kwargs):
        nonlocal qwen_called
        qwen_called = True
        raise AssertionError("Qwen should NEVER be called when NVIDIA model is selected!")

    from ml.qwen_multimodal import qwen_multimodal_engine
    monkeypatch.setattr(qwen_multimodal_engine, "analyze", fake_qwen)

    # Simulate NVIDIA returning 0 findings
    def fake_nvidia(*args, **kwargs):
        return {"findings": [], "model_name": "meta/llama-3.2-11b-vision-instruct", "page_assessment": "benign"}

    monkeypatch.setattr(nvidia_vision_engine, "analyze_screenshot", fake_nvidia)
    monkeypatch.setattr(nvidia_vision_engine, "is_configured", lambda *args, **kwargs: True)

    findings, ms, model_name = inference_engine.run_stage_3_visual(
        page_data={"origin": "https://flipkart.com", "title": "Flipkart"},
        screenshot="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
        elements=[{"selector": ".search", "text": "Search"}],
        vision_model="nvidia_llama_11b"
    )

    assert not qwen_called
    assert "NVIDIA NIM" in model_name
    assert len(findings) == 0

def test_auto_failover_on_503(monkeypatch):
    """Verify when a model hits 503 ResourceExhausted, it automatically fails over to Llama 11B"""
    import urllib.error
    call_models = []

    class DummyResponse:
        def read(self):
            return b'{"choices": [{"message": {"content": "{\\"findings\\": [], \\"page_assessment\\": \\"benign\\", \\"summary\\": \\"Clean\\"} "}}]}'
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass

    def mock_urlopen(req, timeout=45):
        import json
        payload = json.loads(req.data.decode("utf-8"))
        model = payload["model"]
        call_models.append(model)
        if model == "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning":
            # Simulate 503 capacity limit
            raise urllib.error.HTTPError(
                url=req.full_url, code=503, msg="Service Unavailable",
                hdrs={}, fp=None
            )
        # Failover model succeeds
        return DummyResponse()

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)

    res = nvidia_vision_engine.analyze_screenshot(
        screenshot="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
        model_name="nvidia_nemotron_30b",
        api_key_override="nvapi-test-dummy-key-12345678"
    )

    assert "meta/llama-3.2-11b-vision-instruct" in call_models
    assert res["model_name"] == "meta/llama-3.2-11b-vision-instruct"
    assert res["page_assessment"] == "benign"

def test_truncated_json_repair_recovers_findings():
    """Verify truncated model stream is repaired and findings are extracted instead of lost"""
    raw_snippet = '{ "findings": [ { "pattern_category": "false_urgency", "title": "Countdown timer for Karva Chauth collection", "evidence_text": "The timer is displayed in the t'
    parsed = nvidia_vision_engine._clean_and_parse_json(raw_snippet)
    assert len(parsed["findings"]) == 1
    assert parsed["findings"][0]["pattern_category"] == "false_urgency"
    assert parsed["findings"][0]["title"] == "Countdown timer for Karva Chauth collection"

def test_openrouter_502_triggers_nvidia_failover(monkeypatch):
    """Verify when OpenRouter returns 502 (Google AI Studio internal error), it fails over to NVIDIA NIM"""
    import urllib.error
    call_urls = []

    class DummyResponse:
        def read(self):
            return b'{"choices": [{"message": {"content": "{\\"findings\\": []}"}}]}'
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass

    def mock_urlopen(req, timeout=45):
        call_urls.append(req.full_url)
        if "openrouter" in req.full_url:
            raise urllib.error.HTTPError(
                url=req.full_url, code=502, msg="Bad Gateway",
                hdrs={}, fp=None
            )
        return DummyResponse()

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", mock_urlopen)
    monkeypatch.setattr(nvidia_vision_engine, "get_api_key", lambda *a, **k: "nvapi-dummy-key-12345678")
    monkeypatch.setattr(nvidia_vision_engine, "get_openrouter_api_key", lambda *a, **k: "sk-or-v1-dummy-key-12345678")

    res = nvidia_vision_engine.analyze_screenshot(
        screenshot="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
        model_name="openrouter_gemma_26b"
    )

    assert any("openrouter" in u for u in call_urls)
    assert any("nvidia" in u for u in call_urls)
    assert res["model_name"] == "meta/llama-3.2-11b-vision-instruct"
    assert res["failover"] is not None



