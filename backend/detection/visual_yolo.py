"""
Ethical Eye - Optional YOLO11n ONNX visual object detector.

Detects visual UI primitives (popups, cookie banners, fake download buttons,
badge overlays, close icons) on screenshots using an exported YOLO11n ONNX
model (~2.8-10.1 MB on disk).

Graceful fallback: if onnxruntime is not installed or models/yolo11n.onnx is
missing, the detector reports itself unavailable and returns empty findings.
It never raises to the caller; the pipeline falls back to OpenCV + DOM rules.
"""
from __future__ import annotations

import logging
import re
import base64
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "yolo11n.onnx"


def cv2_cvt_rgb_to_bgr(arr: np.ndarray) -> np.ndarray:
    return arr[:, :, ::-1].copy()

INPUT_SIZE = 640
CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 20

# Map exported YOLO11n class names to Ethical Eye pattern categories.
YOLO_CLASS_NAMES = [
    "popup",
    "cookie_banner",
    "consent_dialog",
    "fake_download_button",
    "badge_overlay",
    "close_icon",
    "urgency_pill",
    "countdown_timer",
    "prechecked_checkbox",
    "strikethrough_price",
]

CLASS_TO_CATEGORY = {
    "popup": "obstruction",
    "cookie_banner": "privacy_manipulation",
    "consent_dialog": "privacy_manipulation",
    "fake_download_button": "misdirection",
    "badge_overlay": "false_urgency",
    "close_icon": "obstruction",
    "urgency_pill": "false_urgency",
    "countdown_timer": "false_urgency",
    "prechecked_checkbox": "sneaking_and_hidden_costs",
    "strikethrough_price": "price_comparison_prevention",
}

CLASS_TO_SUBTYPE = {
    "popup": "visual_popup_overlay",
    "cookie_banner": "cookie_consent_banner",
    "consent_dialog": "consent_dialog",
    "fake_download_button": "disguised_download_button",
    "badge_overlay": "urgency_badge_overlay",
    "close_icon": "tiny_close_icon",
    "urgency_pill": "urgency_badge",
    "countdown_timer": "visual_countdown_timer",
    "prechecked_checkbox": "preselected_checkbox",
    "strikethrough_price": "strikethrough_reference_pricing",
}

CLASS_TO_TITLE = {
    "popup": "Visual Popup / Modal Overlay",
    "cookie_banner": "Cookie Consent Banner",
    "consent_dialog": "Consent Dialog",
    "fake_download_button": "Disguised Download Button",
    "badge_overlay": "High-Pressure Urgency Badge",
    "close_icon": "Tiny / Low-Contrast Close Icon",
    "urgency_pill": "Urgency Pill Overlay",
    "countdown_timer": "Visual Countdown Timer",
    "prechecked_checkbox": "Pre-Selected Checkbox",
    "strikethrough_price": "Strikethrough Reference Price",
}

CLASS_TO_ACTION = {
    "popup": "Dismiss the overlay and look for a permanent decline option.",
    "cookie_banner": "Choose Reject All or Manage Preferences instead of Accept All.",
    "consent_dialog": "Review consent options before accepting tracking.",
    "fake_download_button": "Verify the download source before clicking.",
    "badge_overlay": "Verify whether the urgency claim is genuine.",
    "close_icon": "Look carefully for the real close control.",
    "urgency_pill": "Treat saturation badges as marketing, not verified stock.",
    "countdown_timer": "Confirm the deadline is real before acting.",
    "prechecked_checkbox": "Uncheck optional add-ons before paying.",
    "strikethrough_price": "Compare the final price across vendors.",
}

try:
    import onnxruntime as ort

    _ORT_AVAILABLE = True
except Exception:  # pragma: no cover - onnxruntime optional
    ort = None
    _ORT_AVAILABLE = False


class YOLO11nDetector:
    """Lazy ONNX Runtime wrapper around an exported YOLO11n model."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        self.session: Optional[Any] = None
        self.available = False
        self._load()

    def _load(self) -> None:
        if not _ORT_AVAILABLE:
            logger.info("YOLO11n skipped: onnxruntime not installed")
            return
        if not self.model_path.is_file():
            logger.info("YOLO11n skipped: model not found at %s", self.model_path)
            return
        try:
            self.session = ort.InferenceSession(
                str(self.model_path), providers=["CPUExecutionProvider"]
            )
            self.available = True
            logger.info("YOLO11n ONNX detector loaded from %s", self.model_path)
        except Exception as e:
            logger.warning("YOLO11n ONNX load failed: %s", e)
            self.session = None

    @staticmethod
    def _load_image(image_input: Any) -> Optional[np.ndarray]:
        if image_input is None:
            return None
        try:
            if isinstance(image_input, Image.Image):
                img = image_input.convert("RGB")
            elif isinstance(image_input, (str, Path)):
                s = str(image_input).strip()
                if s.startswith("data:image"):
                    import base64
                    import re

                    b64 = re.sub(r"^data:image/[^;]+;base64,", "", s)
                    pad = len(b64) % 4
                    if pad:
                        b64 += "=" * (4 - pad)
                    img = Image.open(BytesIO(base64.b64decode(b64))).convert("RGB")
                else:
                    img = Image.open(s).convert("RGB")
            else:
                return None
            arr = np.array(img)
            return cv2_cvt_rgb_to_bgr(arr)
        except Exception as e:
            logger.warning("YOLO11n image load failed: %s", e)
            return None

    def _preprocess(self, img: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        h, w = img.shape[:2]
        scale = min(INPUT_SIZE / w, INPUT_SIZE / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = np.array(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
        canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)
        top, left = (INPUT_SIZE - nh) // 2, (INPUT_SIZE - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        blob = canvas.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None]
        return blob, scale, (top, left)

    def _postprocess(
        self, outs: List[np.ndarray], scale: float, pad: Tuple[int, int], orig_shape: Tuple[int, int]
    ) -> List[Dict[str, Any]]:
        pred = outs[0]
        if pred.ndim == 3:
            pred = pred[0]
        # Normalize to (N, 5 + num_classes)
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T
        if pred.shape[1] < 5:
            return []
        top, left = pad
        boxes = pred[:, :4]
        obj_conf = pred[:, 4]
        class_probs = pred[:, 5:]
        class_ids = class_probs.argmax(axis=1)
        class_conf = class_probs[np.arange(len(class_ids)), class_ids]
        scores = obj_conf * class_conf

        keep = scores >= CONF_THRESHOLD
        boxes, scores, class_ids = boxes[keep], scores[keep], class_ids[keep]
        if len(boxes) == 0:
            return []

        cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = (cx - bw / 2 - left) / scale
        y1 = (cy - bh / 2 - top) / scale
        x2 = (cx + bw / 2 - left) / scale
        y2 = (cy + bh / 2 - top) / scale
        oh, ow = orig_shape
        x1 = np.clip(x1, 0, ow); y1 = np.clip(y1, 0, oh)
        x2 = np.clip(x2, 0, ow); y2 = np.clip(y2, 0, oh)

        indices = self._nms(np.stack([x1, y1, x2, y2], axis=1), scores, IOU_THRESHOLD)
        findings: List[Dict[str, Any]] = []
        for i in indices[:MAX_DETECTIONS]:
            cls_id = int(class_ids[i])
            name = YOLO_CLASS_NAMES[cls_id] if cls_id < len(YOLO_CLASS_NAMES) else "unknown"
            findings.append(
                {
                    "pattern_category": CLASS_TO_CATEGORY.get(name, "misdirection"),
                    "pattern_subtype": CLASS_TO_SUBTYPE.get(name, "visual_yolo_detection"),
                    "title": CLASS_TO_TITLE.get(name, "Visual UI Element Detected"),
                    "description": (
                        f"YOLO11n visual detector located a {name.replace('_', ' ')} "
                        f"with {float(scores[i]):.0%} confidence."
                    ),
                    "evidence": [
                        {
                            "type": "visual_detection",
                            "value": f"{name} conf={float(scores[i]):.2f}",
                            "source": "YOLO11n ONNX Visual Engine",
                        }
                    ],
                    "confidence": round(float(scores[i]), 3),
                    "severity": "medium",
                    "element_selector": None,
                    "suggested_action": CLASS_TO_ACTION.get(name, "Inspect the flagged visual element."),
                    "bbox": [float(v) for v in (x1[i], y1[i], x2[i] - x1[i], y2[i] - y1[i])],
                    "modality": "visual",
                    "detector": "YOLO11n ONNX",
                    "stage": "stage_3_visual",
                }
            )
        return findings

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> List[int]:
        if len(boxes) == 0:
            return []
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
        order = scores.argsort()[::-1]
        keep: List[int] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(xx2 - xx1, 0) * np.maximum(yy2 - yy1, 0)
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            order = order[1:][iou <= iou_thr]
        return keep

    def detect(self, image_input: Any) -> List[Dict[str, Any]]:
        """Run detection. Returns empty list when unavailable or on any error."""
        if not self.available or self.session is None:
            return []
        try:
            img = self._load_image(image_input)
            if img is None:
                return []
            blob, scale, pad = self._preprocess(img)
            input_name = self.session.get_inputs()[0].name
            outs = self.session.run(None, {input_name: blob})
            return self._postprocess(outs, scale, pad, img.shape[:2])
        except Exception as e:
            logger.warning("YOLO11n inference failed: %s", e)
            return []


# Module-level singleton detector.
_yolo_detector: Optional[YOLO11nDetector] = None


def get_yolo_detector() -> YOLO11nDetector:
    global _yolo_detector
    if _yolo_detector is None:
        _yolo_detector = YOLO11nDetector()
    return _yolo_detector


def analyze_screenshot_yolo(image_input: Any) -> List[Dict[str, Any]]:
    """Convenience entry point: run YOLO11n detection on a screenshot."""
    return get_yolo_detector().detect(image_input)
