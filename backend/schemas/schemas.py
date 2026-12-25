"""
Pydantic Request and Response Schemas for Ethical Eye Backend API.
"""
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class DOMElement(BaseModel):
    selector: Optional[str] = Field(None, description="CSS selector or unique identifier")
    tag_name: Optional[str] = Field("div", description="HTML element tag name")
    text: Optional[str] = Field("", description="Visible text content")
    type: Optional[str] = Field(None, description="Input type if applicable")
    checked: Optional[bool] = Field(False, description="Checkbox or radio checked state")
    required: Optional[bool] = Field(False, description="Form field required state")
    role: Optional[str] = Field(None, description="ARIA role")
    aria_label: Optional[str] = Field(None, description="ARIA label or description")
    class_name: Optional[str] = Field(None, description="CSS class list")
    width: Optional[float] = Field(0.0, description="Rendered width in pixels")
    height: Optional[float] = Field(0.0, description="Rendered height in pixels")
    font_size: Optional[float] = Field(14.0, description="Computed font size in pixels")
    contrast_ratio: Optional[float] = Field(21.0, description="Calculated text contrast ratio")
    opacity: Optional[float] = Field(1.0, description="Computed element opacity")
    has_strikethrough: Optional[bool] = Field(False, description="Whether element has strikethrough styling")
    # UI GBT feature fields (computed client-side, passed through for geometry/contrast model)
    element_type: Optional[str] = Field(None, description="Normalized element type")
    area: Optional[float] = Field(0.0, description="Element area in pixels")
    log_area: Optional[float] = Field(0.0, description="Log1p of element area")
    aspect_ratio: Optional[float] = Field(0.0, description="Width/height aspect ratio")
    is_button: Optional[int] = Field(0, description="Button control flag")
    is_input: Optional[int] = Field(0, description="Input control flag")
    is_link: Optional[int] = Field(0, description="Link flag")
    is_checkbox: Optional[int] = Field(0, description="Checkbox/radio flag")
    is_text: Optional[int] = Field(0, description="Text node flag")
    has_urgency_kw: Optional[int] = Field(0, description="Urgency keyword flag")
    has_confirmshame_kw: Optional[int] = Field(0, description="Confirm-shame keyword flag")
    has_fee_kw: Optional[int] = Field(0, description="Fee keyword flag")
    has_action_kw: Optional[int] = Field(0, description="Action keyword flag")

class TextBlock(BaseModel):
    selector: Optional[str] = Field(None, description="CSS selector for textual container")
    text: str = Field(..., description="Full text snippet extracted from paragraph or heading")
    tag_name: Optional[str] = Field("p", description="HTML tag: p, h1-h6, span, label, div, etc.")
    context: Optional[str] = Field(None, description="Surrounding context or section name")

class ScanRequest(BaseModel):
    origin: str = Field(..., description="Website origin (domain or scheme+host)")
    title: Optional[str] = Field("", description="Page title")
    elements: List[DOMElement] = Field(default_factory=list, description="Candidate visible DOM elements")
    text_blocks: Optional[List[TextBlock]] = Field(default_factory=list, description="Extracted full-page text blocks")
    screenshot: Optional[str] = Field(None, description="Optional base64 encoded screenshot")
    mode: Optional[str] = Field("balanced", description="Operating mode: 'balanced', 'high_precision', or 'high_recall'")
    vision_model: Optional[str] = Field("local_fast", description="Vision model: 'local_fast', 'local_qwen', 'nvidia_llama_11b', 'openrouter_gemma_26b', 'nvidia_nemotron_30b'")
    cloud_opt_in: Optional[bool] = Field(False, description="Explicit opt-in for outbound cloud vision calls (privacy default off)")

class NvidiaConfigResponse(BaseModel):
    is_configured: bool
    active_model: str
    available_models: List[Dict[str, Any]]
    nvidia_configured: Optional[bool] = False
    openrouter_configured: Optional[bool] = False

class NvidiaKeyUpdateRequest(BaseModel):
    api_key: str = Field(..., description="API Key (NVIDIA NIM nvapi-... or OpenRouter sk-or-...)")
    provider: Optional[str] = Field(None, description="Optional provider identifier ('nvidia_nim' or 'openrouter')")


class ProviderInfo(BaseModel):
    id: str = Field(..., description="Provider identifier (local, gemini_flash, groq, nvidia_nim, openrouter)")
    name: str = Field(..., description="Human-readable provider name")
    provider: str = Field(..., description="Provider identifier")
    requires_key: bool = Field(..., description="Whether this provider requires an API key")
    configured: bool = Field(..., description="Whether a valid key is currently configured")
    description: str = Field("", description="Provider description")


class ProvidersConfigResponse(BaseModel):
    providers: List[ProviderInfo]
    default_provider: str = Field("local", description="Default provider (always 'local')")
    local_only_mode: bool = Field(..., description="True when no cloud provider key is configured")


class ProviderKeyRequest(BaseModel):
    provider: str = Field(..., description="Provider identifier")
    api_key: str = Field(..., description="API key for the provider")


class ProviderKeyResponse(BaseModel):
    provider: str
    status: str
    configured: bool
    message: str


class ProviderTestRequest(BaseModel):
    provider: str = Field(..., description="Provider identifier to test")
    api_key: Optional[str] = Field(None, description="Optional API key to test (overrides stored key)")


class ProviderTestResponse(BaseModel):
    provider: str
    configured: bool
    reachable: bool
    latency_ms: float
    message: str

class EvidenceItem(BaseModel):
    type: str
    value: str
    source: str

class ExplanationDetails(BaseModel):
    what_was_detected: str = Field(..., description="Exact textual copy or UI component flagged")
    what_detected: Optional[str] = None
    why_flagged: str = Field(..., description="Clear explanation of the manipulative mechanic")
    category_definition: str = Field(..., description="Plain-English explanation of the dark pattern category")
    evidence_summary: str = Field(..., description="Key technical, visual, or semantic evidence")
    consumer_action: str = Field(..., description="Recommended defensive action for the user")
    consumer_advisory: Optional[str] = None

class FindingResponse(BaseModel):
    finding_id: str
    pattern_category: str
    pattern_subtype: Optional[str] = None
    title: str
    description: str
    evidence: List[EvidenceItem]
    element_selector: Optional[str] = None
    confidence: float
    severity: str
    detector: str
    suggested_action: str
    stage: Optional[str] = "stage_1_text"
    model_provenance: Optional[str] = None
    explanation_details: Optional[ExplanationDetails] = None
    rule_id: Optional[str] = None
    needs_review: Optional[bool] = False
    status: str = "detected"
    feedback_status: Optional[str] = "unreviewed"

class StageReport(BaseModel):
    stage_name: str = Field(..., description="Unique stage identifier: stage_1_text, stage_2_ui, stage_3_visual")
    stage_title: str = Field(..., description="Human-readable stage title")
    status: str = Field("completed", description="Status of the stage: completed, fallback, or skipped")
    model_name: str = Field(..., description="Specific AI model or engine used")
    findings_count: int = Field(0, description="Total findings identified by this stage alone")
    findings: List[FindingResponse] = Field(default_factory=list, description="Findings identified by this stage")
    latency_ms: Optional[float] = Field(0.0, description="Inference latency in milliseconds")
    ad_ms: Optional[float] = Field(None, description="Ad engine latency in milliseconds")
    rules_ms: Optional[float] = Field(None, description="DOM rules latency in milliseconds")
    ui_ms: Optional[float] = Field(None, description="UI classifier latency in milliseconds")
    extra_metrics: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional stage telemetry")

class MultiStageResults(BaseModel):
    stage_1_text: StageReport = Field(..., description="Output from Stage 1: Textual NLP Analysis")
    stage_2_ui: StageReport = Field(..., description="Output from Stage 2: UI Element & Structural Analysis (incl. Ads)")
    stage_3_visual: StageReport = Field(..., description="Output from Stage 3: Visual Analysis (Vision SLM)")

class ScanResponse(BaseModel):
    scan_id: str
    website_origin: str
    page_title: str
    operating_mode: Optional[str] = "balanced"
    risk_score: float
    risk_level: str
    indicator_color: str
    findings_count: int
    findings: List[FindingResponse]
    stages: Optional[MultiStageResults] = None
    executive_summary: Optional[str] = None
    explanation: str
    model_version: str = "3.0.0"
    multimodal_report: Optional[Dict[str, Any]] = None
    page_scan_duration_ms: Optional[float] = None
    qwen_latency_ms: Optional[float] = None
    summary: Optional[Dict[str, Any]] = Field(None, description="Zero-token rule-based summary attached to every scan")

class FeedbackRequest(BaseModel):
    finding_id: str
    feedback_status: str = Field(..., description="'confirmed_dark_pattern', 'false_positive', or 'dismissed'")
    notes: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    models_ready: bool
    version: str
    active_models: Dict[str, bool]
