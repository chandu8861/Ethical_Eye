"""
Ethical Eye - Optional Local VLM Adapter.

Supports:
- LFM2.5-VL-450M (GGUF Q4_0 via llama-cpp-python, ~209 MB, hybrid conv+attention)
- SmolVLM2-256M (transformers or ONNX, Apache 2.0, ~256 MB)
- Qwen3.5-0.8B (optional, kept only for backwards compatibility)

Every backend is optional. Missing weights or missing heavy dependencies degrade
gracefully: `is_available()` returns False and `analyze()` returns None. The
adapter never raises to the caller and never blocks page load.
"""
from __future__ import annotations

import logging
import os
import re
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT_DIR / "models"

# Candidate on-disk weight locations (all gitignored; user-supplied).
LFM25_VL_CANDIDATES = [
    MODELS_DIR / "lfm2.5-vl-450m" / "LFM2.5-VL-450M-Q4_0.gguf",
    MODELS_DIR / "lfm2.5-vl-450m-q4_0.gguf",
    MODELS_DIR / "LFM2.5-VL-450M-Q4_0.gguf",
]
SMOLVLM2_CANDIDATES = [
    MODELS_DIR / "smolvlm2-256m",
    MODELS_DIR / "SmolVLM2-256M",
    MODELS_DIR / "smolvlm2_256m",
]
QWEN_VL_CANDIDATES = [
    MODELS_DIR / "qwen_vl_08b",
    MODELS_DIR / "Qwen3.5-0.8B",
    MODELS_DIR / "qwen3.5-0.8b",
]


def _env_path(names: List[str]) -> Optional[Path]:
    for name in names:
        v = os.getenv(name)
        if v and Path(v).exists():
            return Path(v)
    return None


class LocalVLMAdapter:
    """On-device multimodal adapter with graceful degradation."""

    def __init__(self, preferred: Optional[str] = None):
        self.preferred = preferred
        self.backend: Optional[str] = None
        self.model = None
        self.processor = None
        self._load_attempted = False

    # ------------------------------------------------------------------ load
    def load(self, model_name: Optional[str] = None) -> bool:
        """Attempt to load the first available backend. Returns True if ready."""
        if self._load_attempted:
            return self.backend is not None
        self._load_attempted = True
        target = (model_name or self.preferred or "auto").lower().strip()

        order: List[str] = []
        if target in ("lfm2.5-vl-450m", "lfm25", "lfm"):
            order = ["lfm25_vl"]
        elif target in ("smolvlm2-256m", "smolvlm2", "smol"):
            order = ["smolvlm2"]
        elif target in ("qwen3.5-0.8b", "qwen", "qwen_vl"):
            order = ["qwen"]
        else:
            order = ["lfm25_vl", "smolvlm2", "qwen"]

        for name in order:
            try:
                if name == "lfm25_vl" and self._try_load_lfm25():
                    self.backend = "lfm2.5-vl-450m"
                    return True
                if name == "smolvlm2" and self._try_load_smolvlm2():
                    self.backend = "smolvlm2"
                    return True
                if name == "qwen" and self._try_load_qwen():
                    self.backend = "qwen3.5-0.8b"
                    return True
            except Exception as e:  # pragma: no cover - optional backend
                logger.warning("Local VLM backend %s failed to load: %s", name, e)
        self.backend = None
        return False

    def _candidate(self, paths: List[Path]) -> Optional[Path]:
        env_hit = _env_path(
            ["LFM25_VL_PATH"] if paths is LFM25_VL_CANDIDATES else
            ["SMOLVLM2_PATH"] if paths is SMOLVLM2_CANDIDATES else ["QWEN_VL_PATH"]
        )
        if env_hit:
            return env_hit
        for p in paths:
            if p.exists():
                return p
        return None

    def _try_load_lfm25(self) -> bool:
        ckpt = self._candidate(LFM25_VL_CANDIDATES)
        if not ckpt:
            return False
        try:
            from llama_cpp import Llama  # type: ignore
        except Exception:
            logger.info("LFM2.5-VL-450M skipped: llama-cpp-python not installed")
            return False
        try:
            self.model = Llama(
                model_path=str(ckpt),
                n_ctx=2048,
                n_threads=max(1, os.cpu_count() or 2),
                verbose=False,
            )
            logger.info("Loaded LFM2.5-VL-450M GGUF from %s", ckpt)
            return True
        except Exception as e:
            logger.warning("LFM2.5-VL-450M load failed: %s", e)
            self.model = None
            return False

    def _try_load_smolvlm2(self) -> bool:
        ckpt = self._candidate(SMOLVLM2_CANDIDATES)
        try:
            from transformers import SmolVLMProcessor, SmolVLMForConditionalGeneration  # type: ignore
        except Exception:
            logger.info("SmolVLM2-256M skipped: transformers not installed")
            return False
        try:
            source = str(ckpt) if ckpt else "HuggingFaceTB/SmolVLM2-256M-Video-Instruct"
            self.processor = SmolVLMProcessor.from_pretrained(source, trust_remote_code=True)
            self.model = SmolVLMForConditionalGeneration.from_pretrained(
                source, trust_remote_code=True, device_map="cpu", low_cpu_mem_usage=True
            )
            self.model.eval()
            logger.info("Loaded SmolVLM2-256M from %s", source)
            return True
        except Exception as e:
            logger.warning("SmolVLM2-256M load failed: %s", e)
            self.model = None
            self.processor = None
            return False

    def _try_load_qwen(self) -> bool:
        ckpt = self._candidate(QWEN_VL_CANDIDATES)
        try:
            from transformers import AutoProcessor, AutoModelForCausalLM  # type: ignore
        except Exception:
            logger.info("Qwen3.5-0.8B skipped: transformers not installed")
            return False
        try:
            source = str(ckpt) if ckpt else "Qwen/Qwen3.5-0.8B"
            self.processor = AutoProcessor.from_pretrained(source, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                source, trust_remote_code=True, device_map="cpu", low_cpu_mem_usage=True
            )
            self.model.eval()
            logger.info("Loaded Qwen3.5-0.8B (optional) from %s", source)
            return True
        except Exception as e:
            logger.warning("Qwen3.5-0.8B load failed: %s", e)
            self.model = None
            self.processor = None
            return False

    # ---------------------------------------------------------------- status
    def is_available(self) -> bool:
        return self.backend is not None

    def available_models(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": "lfm2.5-vl-450m",
                "name": "LFM2.5-VL-450M (GGUF Q4_0)",
                "description": "Fast hybrid conv+attention VLM with native bbox grounding.",
                "available": self._candidate(LFM25_VL_CANDIDATES) is not None,
            },
            {
                "id": "smolvlm2-256m",
                "name": "SmolVLM2-256M",
                "description": "Smallest permissive VLM alternative (Apache 2.0).",
                "available": self._candidate(SMOLVLM2_CANDIDATES) is not None,
            },
            {
                "id": "qwen3.5-0.8b",
                "name": "Qwen3.5-0.8B",
                "description": "Optional backwards-compatible VLM (heavy, ~1.69 GB).",
                "available": self._candidate(QWEN_VL_CANDIDATES) is not None,
            },
        ]

    # ---------------------------------------------------------------- analyze
    def analyze(
        self,
        image: Any,
        page_text: str = "",
        elements: Optional[List[Dict[str, Any]]] = None,
        top_k: int = 5,
    ) -> Optional[Dict[str, Any]]:
        """Run VLM inference. Returns None when no backend is available."""
        t0 = time.perf_counter()
        if not self.is_available():
            if not self.load():
                return None

        try:
            if self.backend == "lfm25_vl":
                return self._analyze_lfm25(image, page_text, top_k, t0)
            if self.backend == "smolvlm2":
                return self._analyze_smolvlm2(image, page_text, elements, top_k, t0)
            if self.backend == "qwen":
                return self._analyze_qwen(image, page_text, top_k, t0)
        except Exception as e:  # pragma: no cover - optional backend
            logger.warning("Local VLM inference failed: %s", e)
        return None

    def _load_image(self, image: Any) -> Optional[Image.Image]:
        if image is None:
            return None
        try:
            if isinstance(image, Image.Image):
                return image.convert("RGB")
            if isinstance(image, (str, Path)):
                s = str(image).strip()
                if s.startswith("data:image"):
                    import base64
                    b64 = re.sub(r"^data:image/[^;]+;base64,", "", s)
                    pad = len(b64) % 4
                    if pad:
                        b64 += "=" * (4 - pad)
                    return Image.open(BytesIO(base64.b64decode(b64))).convert("RGB")
                return Image.open(s).convert("RGB")
        except Exception as e:
            logger.warning("Local VLM image load failed: %s", e)
        return None

    def _analyze_lfm25(
        self, image: Any, page_text: str, top_k: int, t0: float
    ) -> Optional[Dict[str, Any]]:
        img = self._load_image(image)
        if img is None or self.model is None:
            return None
        # LFM2.5-VL accepts image + text via llama-cpp chat with image token.
        prompt = (
            "You audit web interfaces for dark patterns. List up to "
            f"{top_k} manipulative UI cues as JSON: "
            '[{{"category","title","evidence","bbox":[x,y,w,h]}}]. '
            f"Page text: {page_text[:400]}"
        )
        try:
            out = self.model.create_chat_completion(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
                temperature=0.0,
                max_tokens=256,
            )
            text = out["choices"][0]["message"]["content"]
        except Exception:
            text = ""
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "model": "LFM2.5-VL-450M",
            "provider": "local_vlm",
            "raw_text": text,
            "findings": self._parse_vlm_json(text),
            "latency_ms": latency_ms,
        }

    def _analyze_smolvlm2(
        self,
        image: Any,
        page_text: str,
        elements: Optional[List[Dict[str, Any]]],
        top_k: int,
        t0: float,
    ) -> Optional[Dict[str, Any]]:
        img = self._load_image(image)
        if img is None or self.model is None or self.processor is None:
            return None
        try:
            import torch  # type: ignore
        except Exception:
            torch = None
        prompt = (
            "You are a dark pattern detection assistant. Respond with ONLY a valid JSON array. "
            f"No prose, no markdown. Analyze the webpage screenshot and return up to {top_k} items. "
            'Each item: {"category": string, "title": string, "evidence": string}. '
            f"Page text: {page_text[:400]}"
        )
        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            chat_prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                images=[img], text=chat_prompt, return_tensors="pt"
            )
            if torch is not None:
                inputs = {k: v for k, v in inputs.items()}
                with torch.no_grad():
                    generated = self.model.generate(**inputs, max_new_tokens=128)
                text = self.processor.batch_decode(generated, skip_special_tokens=True)[0]
            else:
                text = ""
        except Exception:
            text = ""
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "model": "SmolVLM2-256M",
            "provider": "local_vlm",
            "raw_text": text,
            "findings": self._parse_vlm_json(text),
            "latency_ms": latency_ms,
        }

    def _analyze_qwen(
        self, image: Any, page_text: str, top_k: int, t0: float
    ) -> Optional[Dict[str, Any]]:
        # Qwen3.5-0.8B is a text model; image grounding is not available here.
        # Kept for backwards compatibility: returns a text-only hint, no image VLM.
        img = self._load_image(image)
        if img is None or self.model is None:
            return None
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "model": "Qwen3.5-0.8B",
            "provider": "local_vlm",
            "raw_text": "",
            "findings": [],
            "latency_ms": latency_ms,
            "note": "Qwen3.5-0.8B loaded as optional text fallback only.",
        }

    @staticmethod
    def _parse_vlm_json(text: str) -> List[Dict[str, Any]]:
        import json as _json
        import re as _re

        if not text:
            return []
        m = _re.search(r"\[.*\]", text, _re.DOTALL)
        blob = m.group(0) if m else text
        try:
            data = _json.loads(blob)
        except Exception:
            return []
        if not isinstance(data, list):
            return []
        findings: List[Dict[str, Any]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            findings.append(
                {
                    "pattern_category": str(item.get("category", "misdirection")),
                    "title": str(item.get("title", "VLM Finding")),
                    "evidence_text": str(item.get("evidence", ""))[:160],
                    "bbox": item.get("bbox"),
                    "confidence": 0.80,
                    "severity": "medium",
                    "detector": "Local VLM",
                    "stage": "stage_3_visual",
                }
            )
        return findings


# Module-level singleton adapter.
_local_vlm: Optional[LocalVLMAdapter] = None


def get_local_vlm() -> LocalVLMAdapter:
    global _local_vlm
    if _local_vlm is None:
        _local_vlm = LocalVLMAdapter()
    return _local_vlm


def analyze_with_local_vlm(
    image: Any,
    page_text: str = "",
    elements: Optional[List[Dict[str, Any]]] = None,
    model: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Convenience entry point: run the local VLM adapter on a screenshot."""
    adapter = get_local_vlm()
    if model:
        adapter.load(model)
    return adapter.analyze(image=image, page_text=page_text, elements=elements)
