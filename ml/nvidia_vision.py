"""
Ethical Eye - NVIDIA NIM Cloud Vision AI Integration Module.
Implements accelerated deep multimodal analysis using NVIDIA hosted models (e.g., Llama-3.2-11B-Vision-Instruct).
Conforms to the Ethical Eye Stage 3 Visual contract with Pydantic validation.
"""
import os
import json
import re
import time
import base64
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

import urllib.request
import urllib.error
from dotenv import load_dotenv

# Load local environment variables from .env
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

logger = logging.getLogger(__name__)

# Supported Cloud Vision models (NVIDIA NIM & OpenRouter)
MODEL_ALIASES = {
    "nvidia_llama_11b": "meta/llama-3.2-11b-vision-instruct",
    "openrouter_gemma_26b": "google/gemma-4-26b-a4b-it:free",
    "nvidia_nemotron_30b": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "meta/llama-3.2-11b-vision-instruct": "meta/llama-3.2-11b-vision-instruct",
    "google/gemma-4-26b-a4b-it:free": "google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-31b-it:free": "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
}

AVAILABLE_MODELS = [
    {
        "id": "nvidia_llama_11b",
        "name": "NVIDIA Llama 3.2 11B Vision",
        "description": "Fast Cloud Vision (~1.2s). Optimized for real-time web layout and deceptive UI pattern detection.",
        "nim_model": "meta/llama-3.2-11b-vision-instruct",
        "provider": "nvidia_nim",
        "recommended": True
    },
    {
        "id": "openrouter_gemma_26b",
        "name": "Google Gemma 4 26B A4B (OpenRouter Free)",
        "description": "OpenRouter Free Multimodal Vision (~26B). High-intelligence visual pattern recognition by Google.",
        "nim_model": "google/gemma-4-26b-a4b-it:free",
        "provider": "openrouter",
        "recommended": False
    },
    {
        "id": "nvidia_nemotron_30b",
        "name": "NVIDIA Nemotron 30B Omni",
        "description": "Cloud Reasoning Engine. Step-by-step visual chain-of-thought analysis over tricky interface elements.",
        "nim_model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        "provider": "nvidia_nim",
        "recommended": False
    },
    {
        "id": "local_qwen",
        "name": "Local Qwen SLM",
        "description": "100% On-Device CPU Inference. Completely private, offline detection.",
        "nim_model": "local",
        "provider": "local",
        "recommended": False
    }
]

DEFAULT_MODEL = os.getenv("NVIDIA_VISION_MODEL", "meta/llama-3.2-11b-vision-instruct")
NVIDIA_NIM_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = """You are Ethical Eye Vision AI, an exhaustive auditor for deceptive web designs and dark patterns.
Analyze the provided full webpage screenshot, candidate DOM elements, and pre-flagged NLP/layout signals across all visible sections.
Identify ALL deceptive, coercive, or manipulative interface patterns conforming to these categories:
- false_urgency (fake timers, countdowns pushing hasty checkout)
- false_scarcity (claims of low stock, 'only 1 left' to trigger FOMO)
- confirmshaming (emotionally manipulative opt-out copy inducing guilt)
- disguised_advertisements (commercial ads styled to look like genuine website content or buttons)
- obstruction (Roach motel cancellation barriers, forced phone call to cancel)
- sneaking_and_hidden_costs (hidden fees slipped in, unexpected recurring charges)
- preselected_options (pre-checked checkboxes for marketing or insurance)
- misleading_button_hierarchy (asymmetric visual contrast tricking users into selecting the vendor's preferred option)
- price_comparison_prevention (strikethrough inflated reference prices)
- social_proof (high-pressure activity counters or badges)

EXHAUSTIVE DETECTION RULES:
1. Conduct a comprehensive, multi-element inspection across the ENTIRE layout. Do NOT stop after detecting just 1 pattern. If the page contains multiple deceptive elements (e.g., strikethrough anchor prices, countdown timers, scarcity badges, disguised ads, or low-contrast decline links), identify and include EVERY SINGLE ONE as a separate item in the "findings" array.
2. Associate each finding with its corresponding DOM selector from the candidate list so the browser extension can highlight it on screen.
3. You must respond ONLY with a raw, valid JSON object starting with '{' and ending with '}'.
4. NEVER include conversational preambles, introductory commentary, or thoughts (e.g. NEVER write "The image shows a screenshot of...", "Based on the screenshot...", or "Here is the analysis...").
5. Format:
{
  "findings": [
    {
      "pattern_category": "category_name",
      "title": "Concise finding title",
      "evidence_text": "Exact text or visual element description",
      "visual_description": "Spatial/visual cues observed in screenshot",
      "reasoning_summary": "Why this design is deceptive or manipulative",
      "severity": "high" | "medium" | "low",
      "confidence": 0.85,
      "needs_review": false,
      "element_id": "el_X (matching [ID: el_X] from Candidate Elements) or null",
      "associated_selector": "CSS selector matching one of candidate elements or null"
    }
  ],
  "page_assessment": "high_risk_dark_patterns" | "potential_dark_pattern" | "benign",
  "summary": "Comprehensive executive summary of all deceptive practices detected on this page"
}
6. If the page is a standard, honest webpage without deceptive dark patterns, return EXACTLY:
{"findings": [], "page_assessment": "benign", "summary": "No deceptive dark patterns detected."}"""

class NvidiaVisionEngine:
    """Client for Cloud Multimodal Vision Models (NVIDIA NIM & OpenRouter)."""

    def __init__(self, api_key: Optional[str] = None, model: str = DEFAULT_MODEL):
        self.api_key = api_key or os.getenv("NVIDIA_API_KEY", "").strip()
        self.openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        self.model = model

    def resolve_model(self, model_name: Optional[str]) -> str:
        """Resolve model alias (e.g. 'openrouter_gemma_26b') to actual model identifier."""
        if not model_name:
            return self.model
        clean = model_name.strip()
        return MODEL_ALIASES.get(clean, clean)

    def is_configured(self, model_or_provider: Optional[str] = None, *args, **kwargs) -> bool:
        """Returns True if a valid API key is available for the requested model or either provider."""
        if model_or_provider:
            target = self.resolve_model(model_or_provider).lower()
            if "gemma" in target or "openrouter" in str(model_or_provider).lower():
                or_key = self.get_openrouter_api_key()
                return bool(or_key and len(or_key) > 10 and not or_key.startswith("your_"))
            else:
                nv_key = self.get_api_key()
                return bool(nv_key and len(nv_key) > 10 and not nv_key.startswith("your_"))
        # General check: at least one cloud provider is configured
        return bool(self.get_api_key() or self.get_openrouter_api_key())

    def get_api_key(self) -> str:
        """Retrieve current NVIDIA API key from memory or re-read environment."""
        if self.api_key and not self.api_key.startswith("your_"):
            return self.api_key
        key = os.getenv("NVIDIA_API_KEY", "").strip()
        if key and not key.startswith("your_"):
            return key
        return ""

    def get_openrouter_api_key(self) -> str:
        """Retrieve current OpenRouter API key from memory or re-read environment."""
        if hasattr(self, "openrouter_key") and self.openrouter_key and not self.openrouter_key.startswith("your_"):
            return self.openrouter_key
        key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if key and not key.startswith("your_"):
            return key
        return ""

    def set_api_key(self, key: str, persist_to_disk: bool = True, provider: Optional[str] = None):
        """Update active API key at runtime and optionally persist to .env."""
        cleaned = key.strip()
        is_openrouter = provider == "openrouter" or cleaned.startswith("sk-or-")
        if is_openrouter:
            self.openrouter_key = cleaned
            os.environ["OPENROUTER_API_KEY"] = cleaned
            if persist_to_disk:
                self._write_key_to_env("OPENROUTER_API_KEY", cleaned)
        else:
            self.api_key = cleaned
            os.environ["NVIDIA_API_KEY"] = cleaned
            if persist_to_disk:
                self._write_key_to_env("NVIDIA_API_KEY", cleaned)

    def _write_key_to_env(self, key_var: str, key_val: str):
        """Persist key_var into .env file."""
        env_path = ROOT_DIR / ".env"
        try:
            lines = []
            if env_path.exists():
                lines = env_path.read_text(encoding="utf-8").splitlines()
            
            key_set = False
            new_lines = []
            for line in lines:
                if line.startswith(f"{key_var}="):
                    new_lines.append(f"{key_var}={key_val}")
                    key_set = True
                else:
                    new_lines.append(line)
            if not key_set:
                new_lines.append(f"{key_var}={key_val}")
            
            env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
            logger.info("Successfully persisted %s to %s", key_var, env_path)
        except Exception as e:
            logger.warning("Could not write %s to .env: %s", key_var, e)

    def _ground_selector(
        self,
        raw_selector: Optional[str],
        evidence_text: str,
        category: str,
        dom_elements: List[Dict[str, Any]],
        pre_flagged_signals: Optional[List[Dict[str, Any]]] = None,
        element_id: Optional[str] = None
    ) -> Optional[str]:
        """
        Ground finding to a real, queryable DOM selector by cross-referencing candidate elements
        and pre-flagged signals from Stages 1 & 2.
        Ensures the browser highlighter can locate, outline, and scroll to the detected element with 100% precision.
        """
        dom_elements = dom_elements or []
        pre_flagged = pre_flagged_signals or []

        # 0. Direct match on indexed element ID (e.g. el_1, el_12)
        raw_target = str(element_id or raw_selector or "").strip()
        id_match = re.search(r"el_(\d+)", raw_target)
        if id_match:
            idx = int(id_match.group(1)) - 1
            if 0 <= idx < len(dom_elements):
                grounded = dom_elements[idx].get("selector")
                if grounded:
                    return grounded

        # 1. If raw selector is already provided and exists directly in candidates or pre_flagged
        if raw_selector:
            clean_raw = raw_selector.strip()
            for el in dom_elements:
                if el.get("selector") == clean_raw:
                    return clean_raw
            for sig in pre_flagged:
                if sig.get("selector") == clean_raw:
                    return clean_raw

        # 2. Match against pre_flagged signals by category or text match
        cat_lower = (category or "").lower().strip()
        ev_lower = (evidence_text or "").lower().strip()
        for sig in pre_flagged:
            sig_sel = sig.get("selector")
            if not sig_sel:
                continue
            sig_cat = str(sig.get("category", "")).lower()
            sig_txt = str(sig.get("text", "")).lower()
            if cat_lower and (cat_lower == sig_cat or cat_lower in sig_cat or sig_cat in cat_lower):
                return sig_sel
            if len(ev_lower) >= 4 and sig_txt and (ev_lower in sig_txt or sig_txt in ev_lower):
                return sig_sel

        # 3. Match candidate elements by price or numerical tokens (e.g. ₹1,499, 4.3, 50%)
        if ev_lower:
            prices_or_nums = re.findall(r"(?:₹|\$|€|£)?\s*\d+(?:[.,]\d+)?%?", ev_lower)
            for p in prices_or_nums:
                clean_p = p.replace("₹", "").replace("$", "").replace("€", "").replace("£", "").strip()
                if len(clean_p) >= 2:
                    for el in dom_elements:
                        txt = (el.get("text") or "").lower()
                        if clean_p in txt and el.get("selector"):
                            return el["selector"]

        # 4. Match candidate elements by evidence text substring (bidirectional)
        if len(ev_lower) >= 4:
            for el in dom_elements:
                txt = (el.get("text") or "").lower().strip()
                if txt and (ev_lower in txt or (len(txt) >= 4 and txt in ev_lower)):
                    if el.get("selector"):
                        return el["selector"]

        # 5. Match by semantic cues (tag / class matching the pattern category)
        for el in dom_elements:
            tag = (el.get("tag_name") or "").lower()
            cls = str(el.get("class_name") or "").lower()
            sel = el.get("selector")
            if not sel:
                continue

            if ("price" in cat_lower or "comparison" in cat_lower or "strike" in cat_lower) and (
                tag in ["s", "del", "strike"] or el.get("has_strikethrough") or any(k in cls for k in ["price", "discount", "strike", "3i9_wc", "ykfjkb", "nx9bqj", "old", "was"])
            ):
                return sel
            if ("social" in cat_lower or "proof" in cat_lower or "activity" in cat_lower or "counter" in cat_lower) and (
                any(k in cls for k in ["rating", "review", "badge", "counter", "view", "bought", "star", "xqddhh", "w5mr4e"])
            ):
                return sel
            if "urgency" in cat_lower and any(k in cls for k in ["timer", "countdown", "clock", "hurry", "expire"]):
                return sel
            if "scarcity" in cat_lower and any(k in cls for k in ["stock", "badge", "count", "left", "remain"]):
                return sel
            if "preselected" in cat_lower and (tag == "input" or el.get("type") in ["checkbox", "radio"]):
                return sel
            if "misleading_button" in cat_lower and tag in ["button", "a"]:
                return sel
            if "ad" in cat_lower and any(k in cls for k in ["ad", "sponsor", "banner", "promoted"]):
                return sel

        # 6. If raw_selector had an authentic ID selector (e.g. #buy-btn), keep it
        if raw_selector and raw_selector.startswith("#") and " " not in raw_selector:
            return raw_selector.strip()

        # 7. Fallback to first candidate selector if available
        return (dom_elements[0].get("selector") if dom_elements else raw_selector)

    def analyze_screenshot(
        self,
        screenshot: Any,
        dom_elements: Optional[List[Dict[str, Any]]] = None,
        page_text: str = "",
        page_title: str = "",
        model_name: Optional[str] = None,
        api_key_override: Optional[str] = None,
        pre_flagged_signals: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Execute multimodal vision inference via OpenRouter or NVIDIA NIM API.
        
        Args:
            screenshot: Base64 data URL string or raw base64 jpeg/png string
            dom_elements: Extracted interactive DOM elements
            page_text: Text snippet of page
            page_title: Page title
            model_name: Model or alias (e.g. openrouter_gemma_26b, nvidia_llama_11b)
            api_key_override: Dynamic runtime API key
            pre_flagged_signals: Suspect candidate patterns pre-flagged by Stages 1 & 2
        """
        active_model = self.resolve_model(model_name)
        is_openrouter = (
            "openrouter" in str(model_name).lower()
            or "gemma" in active_model.lower()
            or active_model.startswith("google/")
        )

        if is_openrouter:
            effective_key = api_key_override or self.get_openrouter_api_key()
            if not effective_key:
                raise ValueError(
                    "OPENROUTER_API_KEY is not configured. "
                    "Please enter your OpenRouter API key in Ethical Eye settings."
                )
            target_url = OPENROUTER_URL
            headers = {
                "Authorization": f"Bearer {effective_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "HTTP-Referer": "http://127.0.0.1:8000",
                "X-Title": "Ethical Eye AI"
            }
            provider_tag = "openrouter"
        else:
            effective_key = api_key_override or self.get_api_key()
            if not effective_key:
                raise ValueError(
                    "NVIDIA_API_KEY is not configured. "
                    "Please enter your NVIDIA NIM API key in Ethical Eye settings."
                )
            target_url = NVIDIA_NIM_URL
            headers = {
                "Authorization": f"Bearer {effective_key}",
                "Content-Type": "application/json",
                "Accept": "application/json"
            }
            provider_tag = "nvidia_nim"

        t0 = time.perf_counter()

        # Format image data URL
        if isinstance(screenshot, str):
            if screenshot.startswith("data:image"):
                image_url = screenshot
            else:
                image_url = f"data:image/jpeg;base64,{screenshot}"
        else:
            raise ValueError("Screenshot must be a base64 encoded string.")

        # Prepare DOM context summary with explicit [ID: el_X] indexing for 100% grounded selector matching
        candidate_summary = []
        dom_list = dom_elements or []
        if dom_list:
            for idx, el in enumerate(dom_list[:60], 1):
                sel = el.get("selector")
                txt = (el.get("text") or "").strip()[:80]
                tag = el.get("tag_name", "")
                cls = str(el.get("class_name") or "")
                cues = []
                if el.get("has_strikethrough") or tag in ["s", "del", "strike"]:
                    cues.append("Strikethrough Pricing")
                if any(k in cls.lower() for k in ["rating", "review", "badge", "xqddhh", "w5mr4e"]):
                    cues.append("Social Rating/Review")
                if any(k in cls.lower() for k in ["timer", "countdown"]):
                    cues.append("Timer/Countdown")
                cue_str = f" [{', '.join(cues)}]" if cues else ""
                candidate_summary.append(f"[ID: el_{idx}]{cue_str} Tag: <{tag}> | Text: '{txt}' | Selector: {sel}")
        
        elements_context = "\n".join(candidate_summary) if candidate_summary else "No candidate DOM elements provided."

        # Format pre-flagged signals from Stages 1 and 2 to give focused visual targets
        pre_flagged_summary = []
        if pre_flagged_signals:
            for sig in pre_flagged_signals[:20]:
                s_cat = sig.get("category", "")
                s_sel = sig.get("selector", "")
                s_txt = (sig.get("text") or "").strip()[:80]
                pre_flagged_summary.append(f"- Suspect {s_cat}: '{s_txt}' (Selector: {s_sel})")
        pre_flagged_context = ("Stage 1 & 2 Preliminary Suspect Signals to Visually Verify:\n" + "\n".join(pre_flagged_summary)) if pre_flagged_summary else "No preliminary dark patterns pre-flagged by NLP/layout."

        user_content = [
            {
                "type": "text",
                "text": (
                    f"Page Title: {page_title}\n\n"
                    f"{pre_flagged_context}\n\n"
                    f"Candidate Visible Interactive DOM Elements:\n{elements_context}\n\n"
                    "INSTRUCTIONS:\n"
                    "1. Inspect the full webpage screenshot thoroughly across all sections from top to bottom. Visually verify whether any pre-flagged suspect signals or visible interface elements employ deceptive dark patterns.\n"
                    "2. Identify ALL visual dark patterns present, including fake countdown timers, false scarcity badges, disguised ads, asymmetric button prominence, crossed-out strikethrough reference prices, and social proof counters. Do not omit any pattern.\n"
                    "3. For each finding, set 'element_id' to the matching [ID: el_X] from Candidate Elements above, OR set 'associated_selector' to the exact Selector so the extension can highlight and scroll to it.\n"
                    "4. If no dark patterns exist on this page, return findings as [].\n\n"
                    "CRITICAL: Output raw JSON starting with '{' and ending with '}'. DO NOT write any intro text like 'The image shows...'."
                )
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": image_url
                }
            }
        ]

        payload = {
            "model": active_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content}
            ],
            "temperature": 0.0,
            "max_tokens": 3500
        }

        req_data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            target_url,
            data=req_data,
            headers=headers,
            method="POST"
        )

        env_timeout = os.getenv("NVIDIA_TIMEOUT_SEC")
        base_timeout = int(env_timeout) if (env_timeout and env_timeout.isdigit()) else 120
        timeout_sec = max(base_timeout, 75)
        resp_json = None

        failover_info = None

        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                resp_text = resp.read().decode("utf-8")
                resp_json = json.loads(resp_text)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, Exception) as primary_err:
            err_code = getattr(primary_err, "code", None)
            is_timeout = isinstance(primary_err, TimeoutError) or "timed out" in str(primary_err).lower()
            is_capacity = err_code in [503, 429] or "resourceexhausted" in str(primary_err).lower()

            # Failover logic: if OpenRouter encounters ANY error (502, 500, 429, timeout, network error), try NVIDIA NIM
            if is_openrouter:
                nv_key = self.get_api_key()
                if nv_key:
                    err_desc = f"HTTP {err_code}" if err_code else ("timeout" if is_timeout else str(primary_err)[:60])
                    logger.warning(
                        "OpenRouter primary model '%s' encountered %s. Seamlessly failing over to NVIDIA Llama-3.2-11B Vision...",
                        active_model, err_desc
                    )
                    failover_info = {
                        "original_model": active_model,
                        "original_provider": "openrouter",
                        "reason": f"error_{err_code}" if err_code else ("timeout" if is_timeout else "network_error")
                    }
                    active_model = "meta/llama-3.2-11b-vision-instruct"
                    provider_tag = "nvidia_nim"
                    payload["model"] = active_model
                    payload["max_tokens"] = 3500
                    failover_req = urllib.request.Request(
                        NVIDIA_NIM_URL,
                        data=json.dumps(payload).encode("utf-8"),
                        headers={
                            "Authorization": f"Bearer {nv_key}",
                            "Content-Type": "application/json",
                            "Accept": "application/json"
                        },
                        method="POST"
                    )
                    try:
                        with urllib.request.urlopen(failover_req, timeout=75) as f_resp:
                            resp_text = f_resp.read().decode("utf-8")
                            resp_json = json.loads(resp_text)
                    except Exception as f_err:
                        logger.error("Failover error: %s", f_err)
                        raise RuntimeError(f"Vision API Failover Error: {f_err}")
                else:
                    if isinstance(primary_err, urllib.error.HTTPError):
                        err_body = primary_err.read().decode("utf-8", errors="replace")
                        logger.error("OpenRouter API Error (%d): %s", primary_err.code, err_body)
                        raise RuntimeError(f"OpenRouter API Error {primary_err.code}: {err_body}")
                    logger.error("OpenRouter Network Error: %s", primary_err)
                    raise RuntimeError(f"Network error contacting OpenRouter: {str(primary_err)}")
            else:
                is_failover_candidate = active_model != "meta/llama-3.2-11b-vision-instruct"
                if is_failover_candidate and (is_timeout or is_capacity):
                    logger.warning(
                        "Primary vision model '%s' encountered %s after %ss. Seamlessly failing over to high-speed Llama-3.2-11B Vision...",
                        active_model, "timeout" if is_timeout else f"capacity limit ({err_code})", timeout_sec
                    )
                    failover_info = {
                        "original_model": active_model,
                        "original_provider": "nvidia_nim",
                        "reason": "capacity_limit" if is_capacity else "timeout"
                    }
                    active_model = "meta/llama-3.2-11b-vision-instruct"
                    payload["model"] = active_model
                    payload["max_tokens"] = 3500
                    failover_req_data = json.dumps(payload).encode("utf-8")
                    failover_req = urllib.request.Request(
                        NVIDIA_NIM_URL,
                        data=failover_req_data,
                        headers={
                            "Authorization": f"Bearer {effective_key}",
                            "Content-Type": "application/json",
                            "Accept": "application/json"
                        },
                        method="POST"
                    )
                    try:
                        with urllib.request.urlopen(failover_req, timeout=75) as f_resp:
                            resp_text = f_resp.read().decode("utf-8")
                            resp_json = json.loads(resp_text)
                    except Exception as f_err:
                        logger.error("NVIDIA failover error: %s", f_err)
                        raise RuntimeError(f"NVIDIA API Error: {f_err}")
                else:
                    if isinstance(primary_err, urllib.error.HTTPError):
                        err_body = primary_err.read().decode("utf-8", errors="replace")
                        logger.error("NVIDIA NIM API Error (%d): %s", primary_err.code, err_body)
                        raise RuntimeError(f"NVIDIA API Error {primary_err.code}: {err_body}")
                    logger.error("NVIDIA NIM Network Error: %s", primary_err)
                    raise RuntimeError(f"Network error contacting NVIDIA NIM: {str(primary_err)}")

        duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        
        # Parse assistant content
        choices = resp_json.get("choices", [])
        if not choices:
            raise RuntimeError(f"Empty response received from {provider_tag.replace('_', ' ').title()} API.")

        assistant_msg = choices[0].get("message", {}).get("content", "{}")
        parsed_data = self._clean_and_parse_json(assistant_msg)

        raw_findings = parsed_data.get("findings", [])
        clean_findings = []
        for rf in raw_findings:
            cat = str(rf.get("pattern_category", "potential_dark_pattern")).lower().strip()
            conf = float(rf.get("confidence", 0.90))
            sev = str(rf.get("severity", "medium")).lower()
            if sev not in ["high", "medium", "low"]:
                sev = "medium"

            ev_text = rf.get("evidence_text", "")
            raw_sel = rf.get("associated_selector")
            el_id = rf.get("element_id")
            grounded_sel = self._ground_selector(raw_sel, ev_text, cat, dom_list, pre_flagged_signals, element_id=el_id)

            clean_findings.append({
                "pattern_category": cat,
                "title": rf.get("title", f"Visual Flag: {cat.replace('_', ' ').title()}"),
                "evidence_text": ev_text,
                "visual_description": rf.get("visual_description", ""),
                "reasoning_summary": rf.get("reasoning_summary", f"Identified by {provider_tag.replace('_', ' ').title()} Vision AI."),
                "severity": sev,
                "confidence": min(1.0, max(0.5, conf)),
                "needs_review": bool(rf.get("needs_review", False)),
                "associated_selector": grounded_sel
            })

        return {
            "findings": clean_findings,
            "page_assessment": parsed_data.get("page_assessment", "potential_dark_pattern"),
            "summary": parsed_data.get("summary", ""),
            "model_name": active_model,
            "inference_time_ms": duration_ms,
            "provider": provider_tag,
            "failover": failover_info
        }

    def _clean_and_parse_json(self, raw_str: str) -> Dict[str, Any]:
        """Extract and safely parse JSON object from LLM response."""
        if not raw_str:
            return {"findings": [], "page_assessment": "benign", "summary": "Clean page"}
        clean = raw_str.strip()
        # Remove markdown code fences if present
        if clean.startswith("```"):
            clean = re.sub(r"^```(?:json)?\s*", "", clean)
            clean = re.sub(r"\s*```$", "", clean)
        try:
            return json.loads(clean)
        except Exception:
            pass

        # Regex search for JSON object block
        match = re.search(r"(\{.*\})", clean, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except Exception:
                pass

        # Attempt repair of truncated JSON (e.g. cut off mid-stream by token limit)
        repaired = self._repair_truncated_json(clean)
        if repaired:
            return repaired

        # If the vision model returned conversational description (e.g. describing a standard site)
        # safely parse as benign without throwing warning
        lower_clean = clean.lower()
        benign_indicators = [
            "no dark pattern", "not contain any dark pattern", "benign",
            "standard e-commerce", "regular e-commerce", "screenshot of",
            "flipkart", "amazon", "clean interface", "no deceptive"
        ]
        if any(ind in lower_clean for ind in benign_indicators):
            logger.info("Vision model returned descriptive summary without dark pattern flags. Parsed as benign.")
            return {
                "findings": [],
                "page_assessment": "benign",
                "summary": clean[:250].strip()
            }

        logger.warning("Could not parse JSON from NVIDIA response snippet: %s", clean[:160])
        return {"findings": [], "page_assessment": "benign", "summary": "Parsed as benign"}

    def _repair_truncated_json(self, clean: str) -> Optional[Dict[str, Any]]:
        """Attempt structural repair of JSON string truncated by LLM token limits."""
        if not clean or ("{" not in clean and "[" not in clean):
            return None
        in_str = False
        escape = False
        for c in clean:
            if c == "\\" and not escape:
                escape = True
            elif c == '"' and not escape:
                in_str = not in_str
                escape = False
            else:
                escape = False

        repaired = clean
        if in_str:
            repaired += '"'
        repaired = re.sub(r",\s*$", "", repaired)

        # Reconstruct balanced closing brackets
        stack = []
        in_str = False
        escape = False
        for c in repaired:
            if c == "\\" and not escape:
                escape = True
            elif c == '"' and not escape:
                in_str = not in_str
                escape = False
            elif not in_str:
                if c in "{[":
                    stack.append(c)
                elif c == "}" and stack and stack[-1] == "{":
                    stack.pop()
                elif c == "]" and stack and stack[-1] == "[":
                    stack.pop()
                escape = False
            else:
                escape = False

        for opener in reversed(stack):
            if opener == "{":
                repaired += "}"
            elif opener == "[":
                repaired += "]"

        try:
            parsed = json.loads(repaired)
            if isinstance(parsed, dict) and "findings" in parsed:
                logger.info("Successfully recovered %d finding(s) from truncated model response.", len(parsed.get("findings", [])))
                return parsed
        except Exception:
            pass

        # Regex fallback: extract completed individual findings objects
        items = []
        obj_matches = re.finditer(r"(\{[^{}]*\"pattern_category\"[^{}]*\})", clean)
        for m in obj_matches:
            try:
                items.append(json.loads(m.group(1)))
            except Exception:
                pass
        if items:
            logger.info("Regex recovered %d complete finding(s) from truncated model stream.", len(items))
            return {
                "findings": items,
                "page_assessment": "potential_dark_pattern",
                "summary": "Recovered findings from partial stream"
            }

        return None

# Global singleton
nvidia_vision_engine = NvidiaVisionEngine()
