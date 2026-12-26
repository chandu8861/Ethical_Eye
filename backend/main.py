"""
Ethical Eye Backend API Service.
FastAPI application bound to 127.0.0.1:8000.
Endpoints:
- POST /api/v1/scan: DOM analysis, ML classification, rule detection & evidence fusion
- GET /api/v1/health: System and model readiness
- GET /api/v1/stats: Dashboard metrics and category distributions
- GET /api/v1/history: Scan history with individual findings
- DELETE /api/v1/history: Clear local scan history
- POST /api/v1/feedback: Mark findings as true/false positive
"""
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.schemas.schemas import (
    ScanRequest,
    ScanResponse,
    FindingResponse,
    EvidenceItem,
    ExplanationDetails,
    FeedbackRequest,
    HealthResponse,
    NvidiaConfigResponse,
    NvidiaKeyUpdateRequest,
    ProviderInfo,
    ProvidersConfigResponse,
    ProviderKeyRequest,
    ProviderKeyResponse,
    ProviderTestRequest,
    ProviderTestResponse,
)
from backend.version import __version__
from backend.database.database import (
    init_db,
    save_scan,
    get_history,
    clear_history,
    update_feedback,
    get_stats
)
from backend.detection.api_key_manager import api_key_manager
from ml.inference import inference_engine
from backend.detection.visual_yolo import YOLO11nDetector
from backend.detection.local_vlm import LocalVLMAdapter
from ml.nvidia_vision import nvidia_vision_engine, AVAILABLE_MODELS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: initialize database and verify models
    logger.info("Initializing Ethical Eye Database...")
    init_db()
    logger.info("Warming up ML inference engine...")
    inference_engine.load_models()
    yield
    logger.info("Shutting down Ethical Eye Backend...")

app = FastAPI(
    title="Ethical Eye - Dark Pattern Detection API",
    description="Local privacy-preserving backend for detecting, explaining, and scoring dark patterns on websites.",
    version="1.0.0",
    lifespan=lifespan
)

# CORS configuration allowing browser extensions and local origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", tags=["General"])
async def root():
    return {
        "service": "Ethical Eye Detection Backend",
        "version": __version__,
        "status": "online",
        "privacy": "100% Local Inference (No Cloud Data Transmission)"
    }

@app.get("/api/v1/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    text_ready = inference_engine.text_binary_clf is not None
    ui_ready = inference_engine.ui_binary_clf is not None
    yolo_ready = YOLO11nDetector().available
    vlm_adapter = LocalVLMAdapter(preferred="smolvlm2-256m")
    vlm_ready = vlm_adapter.load("smolvlm2-256m")
    vlm_name = vlm_adapter.backend if vlm_ready else False
    if vlm_name == "smolvlm2":
        vlm_name = "smolvlm2-256m"
    return HealthResponse(
        status="healthy",
        models_ready=(text_ready or ui_ready or yolo_ready or bool(vlm_ready)),
        version=__version__,
        active_models={
            "text_baseline": text_ready,
            "ui_element": ui_ready,
            "opencv": True,
            "yolo11n_onnx": yolo_ready,
            "local_vlm": vlm_name,
            "qwen_multimodal_slm": False,
            "fallback_only": False
        }
    )

def generate_executive_summary(findings: list, risk_score: float, risk_level: str, origin: str) -> str:
    count = len(findings)
    if count == 0:
        return f"Clean & Transparent: No known deceptive interface patterns were identified across the scanned page of {origin}. The layout complies with ethical consumer standards."
    
    categories = list(set(f.get("pattern_category", "dark_pattern").replace("_", " ") for f in findings))
    cat_str = ", ".join(categories[:4])
    
    if risk_level == "high" or risk_score > 65:
        posture = "High Behavioral Manipulation"
        advice = "Exercise extreme caution: check for pre-selected optional fees, disguised partner ad widgets, and countdown timers before confirming commitments or making payments."
    elif risk_level == "medium" or risk_score > 25:
        posture = "Moderate Deceptive Tactics"
        advice = "Review itemized billing terms and confirm choices independently of high-pressure prompts or emotional decline copy."
    else:
        posture = "Low-Risk / Minor Deceptive Cues"
        advice = "Standard caution recommended; verify consent toggles and external sponsor links."
        
    return f"{posture}: {count} deceptive pattern(s) identified across {origin} involving {cat_str}. {advice}"

@app.post("/api/v1/scan", response_model=ScanResponse, tags=["Detection"])
async def scan_page(req: ScanRequest):
    """
    Analyze visible page elements, execute rule-based, classical ML, and UI detectors,
    fuse evidence, compute calibrated risk score, and persist results locally.
    If a screenshot is provided, automatically engages Qwen Multimodal SLM.
    """
    import time
    t0 = time.perf_counter()
    try:
        elements_data = [elem.model_dump() for elem in req.elements]
        text_blocks_data = [tb.model_dump() for tb in req.text_blocks] if req.text_blocks else []
        page_payload = {
            "origin": req.origin,
            "title": req.title or "",
            "elements": elements_data,
            "text_blocks": text_blocks_data,
            "screenshot": req.screenshot
        }
        mode = req.mode or "balanced"
        
        qwen_latency = None
        # If screenshot is provided, run 2-stage multimodal analysis; otherwise fast scan
        if req.screenshot:
            result = inference_engine.analyze_multimodal_page(
                page_payload, screenshot=req.screenshot, mode=mode, vision_model=req.vision_model,
                cloud_opt_in=getattr(req, "cloud_opt_in", False)
            )
            if result.get("multimodal_report"):
                qwen_latency = result["multimodal_report"].get("inference_time_ms")
        else:
            result = inference_engine.analyze_page(
                page_payload, mode=mode, vision_model=req.vision_model,
                cloud_opt_in=getattr(req, "cloud_opt_in", False)
            )
            
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        exec_summary = result.get("executive_summary") or generate_executive_summary(result["findings"], result["risk_score"], result["risk_level"], result["website_origin"])
        
        # Persist scan in SQLite
        save_scan(
            scan_data={
                "scan_id": result["scan_id"],
                "website_origin": result["website_origin"],
                "page_title": result["page_title"],
                "risk_score": result["risk_score"],
                "risk_level": result["risk_level"],
                "scan_status": "completed",
                "model_version": result["model_version"]
            },
            findings=result["findings"]
        )
        
        findings_resp = [
            FindingResponse(
                finding_id=f["finding_id"],
                pattern_category=f["pattern_category"],
                pattern_subtype=f.get("pattern_subtype"),
                title=f["title"],
                description=f["description"],
                evidence=[EvidenceItem(**ev) for ev in f.get("evidence", [])],
                element_selector=f.get("element_selector"),
                confidence=f["confidence"],
                severity=f["severity"],
                detector=f["detector"],
                suggested_action=f["suggested_action"],
                stage=f.get("stage", "stage_1_text"),
                model_provenance=f.get("model_provenance"),
                explanation_details=ExplanationDetails(**f["explanation_details"]) if f.get("explanation_details") else None,
                rule_id=f.get("rule_id"),
                needs_review=f.get("needs_review", False),
                status=f.get("status", "detected"),
                feedback_status="unreviewed"
            ) for f in result["findings"]
        ]
        
        return ScanResponse(
            scan_id=result["scan_id"],
            website_origin=result["website_origin"],
            page_title=result["page_title"],
            operating_mode=mode,
            risk_score=result["risk_score"],
            risk_level=result["risk_level"],
            indicator_color=result["indicator_color"],
            findings_count=result["findings_count"],
            findings=findings_resp,
            stages=result.get("stages"),
            explanation=result["explanation"],
            model_version=result["model_version"],
            multimodal_report=result.get("multimodal_report"),
            executive_summary=exec_summary,
            summary=result.get("summary"),
            page_scan_duration_ms=elapsed_ms,
            qwen_latency_ms=qwen_latency
        )
    except Exception as e:
        logger.error("Scan processing error: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Scan error: {str(e)}"
        )

@app.post("/api/v1/scan_multimodal", response_model=ScanResponse, tags=["Detection"])
async def scan_multimodal(req: ScanRequest):
    """
    Dedicated endpoint for comprehensive Second-Stage Multimodal scan with Qwen SLM.
    Analyzes full-page screenshot along with visible text and DOM elements.
    """
    import time
    t0 = time.perf_counter()
    try:
        elements_data = [elem.model_dump() for elem in req.elements]
        text_blocks_data = [tb.model_dump() for tb in req.text_blocks] if req.text_blocks else []
        page_payload = {
            "origin": req.origin,
            "title": req.title or "",
            "elements": elements_data,
            "text_blocks": text_blocks_data,
            "screenshot": req.screenshot
        }
        mode = req.mode or "balanced"
        result = inference_engine.analyze_multimodal_page(
            page_payload, screenshot=req.screenshot, mode=mode, vision_model=req.vision_model,
            cloud_opt_in=getattr(req, "cloud_opt_in", False)
        )
        
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        qwen_latency = None
        if result.get("multimodal_report"):
            qwen_latency = result["multimodal_report"].get("inference_time_ms")
        if qwen_latency is None:
            qwen_latency = elapsed_ms
            
        exec_summary = result.get("executive_summary") or generate_executive_summary(result["findings"], result["risk_score"], result["risk_level"], result["website_origin"])
        
        save_scan(
            scan_data={
                "scan_id": result["scan_id"],
                "website_origin": result["website_origin"],
                "page_title": result["page_title"],
                "risk_score": result["risk_score"],
                "risk_level": result["risk_level"],
                "scan_status": "completed",
                "model_version": result["model_version"]
            },
            findings=result["findings"]
        )
        
        findings_resp = [
            FindingResponse(
                finding_id=f["finding_id"],
                pattern_category=f["pattern_category"],
                pattern_subtype=f.get("pattern_subtype"),
                title=f["title"],
                description=f["description"],
                evidence=[EvidenceItem(**ev) for ev in f.get("evidence", [])],
                element_selector=f.get("element_selector"),
                confidence=f["confidence"],
                severity=f["severity"],
                detector=f["detector"],
                suggested_action=f["suggested_action"],
                stage=f.get("stage", "stage_1_text"),
                model_provenance=f.get("model_provenance"),
                explanation_details=ExplanationDetails(**f["explanation_details"]) if f.get("explanation_details") else None,
                rule_id=f.get("rule_id"),
                needs_review=f.get("needs_review", False),
                status=f.get("status", "detected"),
                feedback_status="unreviewed"
            ) for f in result["findings"]
        ]
        
        return ScanResponse(
            scan_id=result["scan_id"],
            website_origin=result["website_origin"],
            page_title=result["page_title"],
            operating_mode=mode,
            risk_score=result["risk_score"],
            risk_level=result["risk_level"],
            indicator_color=result["indicator_color"],
            findings_count=result["findings_count"],
            findings=findings_resp,
            stages=result.get("stages"),
            explanation=result["explanation"],
            model_version=result["model_version"],
            multimodal_report=result.get("multimodal_report"),
            executive_summary=exec_summary,
            summary=result.get("summary"),
            page_scan_duration_ms=elapsed_ms,
            qwen_latency_ms=qwen_latency
        )
    except Exception as e:
        logger.error("Multimodal scan error: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Multimodal scan error: {str(e)}"
        )

@app.get("/api/v1/history", tags=["History"])
async def scan_history(limit: int = 50):
    """Retrieve recent scan history and associated findings"""
    try:
        return get_history(limit=limit)
    except Exception as e:
        logger.error("Error retrieving history: %s", e)
        raise HTTPException(status_code=500, detail="Failed to fetch history")

@app.delete("/api/v1/history", tags=["History"])
async def clear_scan_history():
    """Clear all stored scan history and findings"""
    try:
        clear_history()
        return {"status": "success", "message": "Scan history cleared successfully"}
    except Exception as e:
        logger.error("Error clearing history: %s", e)
        raise HTTPException(status_code=500, detail="Failed to clear history")

@app.get("/api/v1/stats", tags=["Dashboard"])
async def dashboard_stats():
    """Get aggregated statistics for extension dashboard"""
    try:
        return get_stats()
    except Exception as e:
        logger.error("Error fetching stats: %s", e)
        raise HTTPException(status_code=500, detail="Failed to fetch statistics")

@app.post("/api/v1/feedback", tags=["Feedback"])
async def submit_feedback(req: FeedbackRequest):
    """Update feedback status for a detected finding (e.g. mark false positive)"""
    success = update_feedback(req.finding_id, req.feedback_status)
    if not success:
        raise HTTPException(status_code=404, detail="Finding ID not found")
    return {
        "status": "success",
        "finding_id": req.finding_id,
        "feedback_status": req.feedback_status
    }

@app.get("/api/v1/config/nvidia", response_model=NvidiaConfigResponse, tags=["Configuration"])
async def get_nvidia_config():
    """Check Cloud Vision API Key status and retrieve selectable vision models."""
    nv_cfg = nvidia_vision_engine.is_configured("nvidia_llama_11b")
    or_cfg = nvidia_vision_engine.is_configured("openrouter_gemma_26b")
    return NvidiaConfigResponse(
        is_configured=nv_cfg or or_cfg,
        nvidia_configured=nv_cfg,
        openrouter_configured=or_cfg,
        active_model=nvidia_vision_engine.model,
        available_models=AVAILABLE_MODELS
    )

@app.post("/api/v1/config/nvidia", tags=["Configuration"])
async def set_nvidia_key(req: NvidiaKeyUpdateRequest):
    """Update runtime and persisted NVIDIA NIM or OpenRouter API key."""
    key = req.api_key.strip()
    if not key or len(key) < 10:
        raise HTTPException(status_code=400, detail="Invalid API key format. Key must be at least 10 characters.")
    
    is_openrouter = req.provider == "openrouter" or key.startswith("sk-or-")
    provider = "openrouter" if is_openrouter else "nvidia_nim"
    nvidia_vision_engine.set_api_key(key, persist_to_disk=True, provider=provider)
    
    label = "OpenRouter" if is_openrouter else "NVIDIA NIM"
    return {
        "status": "success",
        "provider": provider,
        "message": f"{label} API Key successfully saved and activated.",
        "is_configured": True,
        "nvidia_configured": nvidia_vision_engine.is_configured("nvidia_llama_11b"),
        "openrouter_configured": nvidia_vision_engine.is_configured("openrouter_gemma_26b")
    }

@app.get("/api/v1/config/providers", response_model=ProvidersConfigResponse, tags=["Configuration"])
async def list_providers():
    """List all supported inference providers and their configured status."""
    providers = api_key_manager.providers()
    cloud_configured = any(
        p["configured"] and p["id"] != "local" for p in providers
    )
    return ProvidersConfigResponse(
        providers=[ProviderInfo(**p) for p in providers],
        default_provider="local",
        local_only_mode=not cloud_configured,
    )

@app.post("/api/v1/config/providers", response_model=ProviderKeyResponse, tags=["Configuration"])
async def set_provider_key(req: ProviderKeyRequest):
    """Save or clear an API key for a supported provider."""
    try:
        result = api_key_manager.set_key(req.provider, req.api_key, persist_to_disk=True)
        return ProviderKeyResponse(
            provider=result["provider"],
            status=result["status"],
            configured=result["configured"],
            message=result["message"],
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v1/config/test_provider", response_model=ProviderTestResponse, tags=["Configuration"])
async def test_provider(req: ProviderTestRequest):
    """Probe provider connectivity without sending page content.

    Reaches provider metadata endpoints only to confirm a key is reachable.
    No page data, DOM, or screenshots are transmitted.
    """
    result = api_key_manager.test_provider(req.provider, req.api_key)
    return ProviderTestResponse(
        provider=result["provider"],
        configured=result["configured"],
        reachable=result["reachable"],
        latency_ms=result["latency_ms"],
        message=result["message"],
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=False)
