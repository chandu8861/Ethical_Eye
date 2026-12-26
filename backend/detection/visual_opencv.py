"""
Ethical Eye - Fast Local Visual Analysis (OpenCV).
CPU-only visual heuristics on JPEG screenshots, target < 100 ms.

Provides:
- Rendered-pixel contrast sampling inside element bounding boxes.
- Visual salience / color prominence asymmetry (HSV/LAB).
- Backdrop dim ratio (blocking modal signal).
- Urgency badge density (high-saturation red/orange pills).
- ROI cropper for Stage 3 AI verification (max 512 px edge, JPEG q=0.75).

All entry points degrade gracefully: return empty findings on missing image
or OpenCV error, never raise to the caller.
"""
from __future__ import annotations

import base64
import logging
import re
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

MAX_EDGE = 1024
JPEG_QUALITY = 0.75
ROI_PADDING = 32
ROI_MAX_EDGE = 512

BACKDROP_DIM_THRESHOLD = 0.35
URGENCY_BADGE_DENSITY_THRESHOLD = 0.025
SALIENCE_ASYMMETRY_RATIO = 3.5

# OpenCV hue is 0..180. Red wraps at both ends.
RED_ORANGE_HUE_LO = 0
RED_ORANGE_HUE_HI = 18
RED_WRAP_HUE_LO = 162
LOW_SAT = 90
LOW_VAL = 70


def _decode_image_source(source: str) -> Optional[Image.Image]:
    """Decode an image from a file path, data URL, or raw base64 string.

    Accepts:
      - an existing file path (absolute or repo-relative), or
      - a data URL: data:image/<type>;base64,<payload>, or
      - raw base64 with no prefix (the common case when a screenshot is
        sent over the API as a bare base64 string).

    Returns a PIL RGB Image, or None if the source cannot be decoded.
    """
    s = (source or "").strip()
    if not s:
        return None
    if s.startswith("data:image"):
        b64 = re.sub(r"^data:image/[^,]*;base64,", "", s, flags=re.IGNORECASE)
    else:
        # Prefer a real file path when it exists; otherwise treat as base64.
        p = Path(s)
        if not p.is_absolute():
            p = Path(__file__).resolve().parents[2] / p
        if p.exists():
            try:
                return Image.open(p).convert("RGB")
            except Exception:
                return None
        b64 = s
    try:
        if "," in b64 and not s.startswith("data:image"):
            b64 = b64.split(",", 1)[1]
        pad = len(b64) % 4
        if pad:
            b64 += "=" * (4 - pad)
        return Image.open(BytesIO(base64.b64decode(b64))).convert("RGB")
    except Exception as e:
        logger.warning("Could not decode image source: %s", e)
        return None


def load_image(image_input: Any) -> Optional[np.ndarray]:
    """Accept a PIL Image, filesystem path, data URL, or raw base64 -> BGR numpy array.

    The longest edge is downscaled to MAX_EDGE for CPU speed.
    Returns None if the image cannot be decoded.
    """
    if image_input is None:
        return None
    try:
        if isinstance(image_input, Image.Image):
            img = image_input.convert("RGB")
        elif isinstance(image_input, (str, Path)):
            img = _decode_image_source(str(image_input))
            if img is None:
                return None
        else:
            return None

        arr = np.array(img)
        h, w = arr.shape[:2]
        scale = min(1.0, MAX_EDGE / max(h, w))
        if scale < 1.0:
            arr = cv2.resize(
                arr,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    except Exception as e:
        logger.warning("OpenCV image load failed: %s", e)
        return None


def measure_backdrop_dim(img: np.ndarray) -> float:
    """Fraction of viewport covered by a dark, low-saturation overlay.

    A blocking modal backdrop flattens to a large dark desaturated region.
    Returns value in [0, 1]. > 0.35 signals a blocking modal.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dark = (hsv[:, :, 2] < 90) & (hsv[:, :, 1] < 60)
    return float(np.clip(dark.mean(), 0.0, 1.0))


def measure_urgency_badge_density(img: np.ndarray) -> float:
    """Fraction of pixels that are high-saturation red/orange (urgency pills)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].astype(np.int16)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    red_mask = (
        ((hue <= RED_ORANGE_HUE_HI) | (hue >= RED_WRAP_HUE_LO))
        & (sat > LOW_SAT)
        & (val > LOW_VAL)
    )
    return float(np.clip(red_mask.mean(), 0.0, 1.0))


def measure_color_prominence(img: np.ndarray) -> Dict[str, float]:
    """Per-hue color prominence in HSV. Returns dominant share and runner-up share."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].astype(np.int32)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    # Weight pixels by saturation * value (prominent = colorful and bright)
    weight = np.clip(sat / 255.0, 0.0, 1.0) * np.clip(val / 255.0, 0.0, 1.0)
    total = float(weight.sum()) + 1e-6
    hist = np.bincount(hue.ravel(), weights=weight.ravel(), minlength=180)
    share = hist / total
    top_idx = int(np.argmax(share))
    top_share = float(share[top_idx])
    # runner-up excluding the dominant bin
    masked = np.where(np.arange(180) == top_idx, 0.0, share)
    runner_up_share = float(masked.max())
    return {
        "dominant_hue": float(top_idx),
        "dominant_share": top_share,
        "runner_up_share": runner_up_share,
        "asymmetry_ratio": top_share / (runner_up_share + 1e-6),
    }


def crop_roi(
    img: np.ndarray,
    bbox: Tuple[int, int, int, int],
    padding: int = ROI_PADDING,
    max_edge: int = ROI_MAX_EDGE,
    quality: float = JPEG_QUALITY,
) -> bytes:
    """Crop a flagged region with padding, cap the longest edge, JPEG-encode."""
    h, w = img.shape[:2]
    x, y, bw, bh = bbox
    x0 = max(0, int(x) - padding)
    y0 = max(0, int(y) - padding)
    x1 = min(w, int(x + bw) + padding)
    y1 = min(h, int(y + bh) + padding)
    if x1 <= x0 or y1 <= y0:
        return b""
    crop = img[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    scale = min(1.0, max_edge / max(ch, cw))
    if scale < 1.0:
        crop = cv2.resize(
            crop,
            (max(1, int(cw * scale)), max(1, int(ch * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(
        ".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality * 100)]
    )
    return buf.tobytes() if ok else b""


def _element_bbox(element: Dict[str, Any], img_w: int, img_h: int) -> Optional[Tuple[int, int, int, int]]:
    """Extract (x, y, w, h) from an element if rendered coordinates are available."""
    try:
        x = int(element.get("left", element.get("x", 0)))
        y = int(element.get("top", element.get("y", 0)))
        bw = int(element.get("width", 0))
        bh = int(element.get("height", 0))
        if bw <= 0 or bh <= 0:
            return None
        return (x, y, bw, bh)
    except (TypeError, ValueError):
        return None


def check_rendered_contrast(
    img: np.ndarray, elements: Optional[List[Dict[str, Any]]]
) -> List[Dict[str, Any]]:
    """Sample foreground text vs actual background pixels inside element boxes.

    Catches gradient/image backgrounds that DOM CSS contrast checks miss.
    Only runs for elements that expose rendered left/top/width/height.
    Each flagged element also produces an ROI crop (JPEG bytes, base64-encoded
    in the finding) for Stage 3 AI verification.
    """
    import base64 as _b64

    if not elements:
        return []
    findings: List[Dict[str, Any]] = []
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    for el in elements:
        bbox = _element_bbox(el, w, h)
        if bbox is None:
            continue
        x, y, bw, bh = bbox
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(w, x + bw)
        y1 = min(h, y + bh)
        if x1 <= x0 or y1 <= y0 or (x1 - x0) < 8 or (y1 - y0) < 8:
            continue
        roi = gray[y0:y1, x0:x1]
        if roi.size == 0:
            continue
        # Bright text on dark bg (or vice versa) => high std spread.
        lo = float(np.percentile(roi, 10))
        hi = float(np.percentile(roi, 90))
        contrast = (hi - lo) / 255.0
        text = str(el.get("text", "")).strip()
        if contrast < 0.18 and len(text) > 1 and any(
            k in text.lower() for k in ["cancel", "decline", "reject", "no thanks", "opt out", "close"]
        ):
            # Produce an ROI crop for Stage 3 VLM verification.
            crop_bytes = crop_roi(img, (x, y, bw, bh))
            roi_b64 = _b64.b64encode(crop_bytes).decode("ascii") if crop_bytes else ""
            findings.append(
                {
                    "pattern_category": "misdirection",
                    "pattern_subtype": "rendered_contrast_camouflage",
                    "title": "Camouflaged Low-Contrast Decline Option",
                    "description": (
                        "Rendered pixels inside the element show low contrast "
                        f"({contrast:.2f}) on the actual background."
                    ),
                    "evidence": [
                        {
                            "type": "visual_contrast",
                            "value": f"rendered_contrast={contrast:.2f}",
                            "source": "OpenCV Visual Engine",
                        }
                    ],
                    "confidence": 0.80,
                    "severity": "high",
                    "element_selector": el.get("selector"),
                    "suggested_action": "Look carefully for grayed-out opt-out links before confirming.",
                    "modality": "visual",
                    "roi_crop_b64": roi_b64,
                }
            )
    return findings


def analyze_screenshot(
    image_input: Any,
    elements: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Run the full OpenCV visual pipeline on a screenshot.

    Returns a list of finding dicts shaped for the inference pipeline
    (detector, stage, modality fields included).
    """
    img = load_image(image_input)
    if img is None:
        return []

    h, w = img.shape[:2]
    findings: List[Dict[str, Any]] = []

    try:
        # 1. Backdrop dim ratio (blocking modal)
        dim_ratio = measure_backdrop_dim(img)
        if dim_ratio > BACKDROP_DIM_THRESHOLD:
            findings.append(
                {
                    "pattern_category": "obstruction",
                    "pattern_subtype": "blocking_modal_overlay",
                    "title": "Blocking Modal Overlay Detected",
                    "description": (
                        f"A dimmed overlay covers approximately "
                        f"{int(dim_ratio * 100)}% of the viewport, "
                        "trapping focus behind a dialog."
                    ),
                    "evidence": [
                        {
                            "type": "backdrop_dim_ratio",
                            "value": f"{dim_ratio:.2f}",
                            "source": "OpenCV Visual Engine",
                        }
                    ],
                    "confidence": 0.82,
                    "severity": "high",
                    "element_selector": None,
                    "suggested_action": "Dismiss the overlay or look for a close control before continuing.",
                    "modality": "visual",
                }
            )

        # 2. Urgency badge density (red/orange pills near timers/prices)
        urgency_density = measure_urgency_badge_density(img)
        if urgency_density > URGENCY_BADGE_DENSITY_THRESHOLD:
            findings.append(
                {
                    "pattern_category": "false_urgency",
                    "pattern_subtype": "urgency_badge_overlay",
                    "title": "High-Saturation Urgency Badge Detected",
                    "description": (
                        f"High-saturation red/orange urgency pixels cover "
                        f"{int(urgency_density * 1000) / 10:.1f}% of the frame, "
                        "consistent with artificial scarcity/pressure badges."
                    ),
                    "evidence": [
                        {
                            "type": "urgency_badge_density",
                            "value": f"{urgency_density:.4f}",
                            "source": "OpenCV Visual Engine",
                        }
                    ],
                    "confidence": 0.72,
                    "severity": "medium",
                    "element_selector": None,
                    "suggested_action": "Verify whether the countdown or scarcity claim is genuine before acting.",
                    "modality": "visual",
                }
            )

        # 3. Salience / color prominence asymmetry
        prominence = measure_color_prominence(img)
        if prominence["asymmetry_ratio"] > SALIENCE_ASYMMETRY_RATIO:
            findings.append(
                {
                    "pattern_category": "misdirection",
                    "pattern_subtype": "visual_salience_asymmetry",
                    "title": "Visual Salience Asymmetry Detected",
                    "description": (
                        "One color dominates the page prominence "
                        f"({prominence['dominant_share']:.0%} vs "
                        f"{prominence['runner_up_share']:.0%} runner-up), "
                        "which can steer attention toward a single action."
                    ),
                    "evidence": [
                        {
                            "type": "salience_ratio",
                            "value": f"{prominence['asymmetry_ratio']:.2f}x",
                            "source": "OpenCV Visual Engine",
                        }
                    ],
                    "confidence": 0.68,
                    "severity": "medium",
                    "element_selector": None,
                    "suggested_action": "Compare all available actions equally before selecting the most prominent one.",
                    "modality": "visual",
                }
            )

        # 4. Rendered-pixel contrast for elements with coordinates
        findings.extend(check_rendered_contrast(img, elements))

    except Exception as e:
        logger.warning("OpenCV visual analysis error: %s", e)

    return findings
