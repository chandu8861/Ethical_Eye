"""
Shared UI feature extraction for Ethical Eye.
Deterministic 18-feature vector used by both training and inference.
"""
from typing import Dict, Any
import math


def _num(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float(default)


def extract_ui_features(element: Dict[str, Any]) -> list:
    w = max(0.0, min(2000.0, _num(element.get("width", 0.0))))
    h = max(0.0, min(2000.0, _num(element.get("height", 0.0))))
    area = w * h
    aspect_ratio = min(50.0, w / (h + 1e-4))
    viewport_area = 1920.0 * 1080.0
    viewport_area_ratio = min(1.0, area / viewport_area)
    is_above_fold = 1.0 if _num(element.get("y", 0.0)) < 800 else 0.0

    font_size = _num(element.get("font_size", 14.0))
    font_weight_raw = str(element.get("font_weight", "") or "").lower()
    font_weight_num = 700.0 if "bold" in font_weight_raw or "700" in font_weight_raw else 400.0
    opacity = _num(element.get("opacity", 1.0))
    z_index = _num(element.get("z_index", 0.0))
    z_index_norm = min(1.0, z_index / 1000.0) if z_index else 0.0
    border_radius = _num(element.get("border_radius", 0.0))

    cr = _num(element.get("contrast_ratio", 21.0))
    is_primary_color = 1.0 if str(element.get("background_color", "")).lower() in ("#10b981", "#16a34a", "#2563eb", "#dc2626", "green", "blue", "red") else 0.0
    # sibling asymmetry approximations (use provided if available)
    sibling_area_ratio = _num(element.get("sibling_area_ratio", 1.0))
    sibling_contrast_diff = _num(element.get("sibling_contrast_diff", 0.0))

    tag = str(element.get("tag_name", "") or "").lower()
    role = str(element.get("role", "") or "").lower()
    is_button_or_link = 1.0 if (tag in ("button", "a") or role == "button" or "btn" in str(element.get("class_name", "")).lower()) else 0.0
    is_checkbox_prechecked = 1.0 if (tag == "input" and str(element.get("type", "")).lower() == "checkbox" and bool(element.get("checked"))) else 0.0
    has_close_icon_shape = 1.0 if (str(element.get("text", "")).strip().lower() in ("x", "close", "×", "✕") ) else 0.0

    return [
        w, h, area, aspect_ratio, viewport_area_ratio, is_above_fold,
        font_size, font_weight_num, opacity, z_index_norm, border_radius,
        cr, sibling_area_ratio, sibling_contrast_diff, is_primary_color,
        is_button_or_link, is_checkbox_prechecked, has_close_icon_shape,
    ]


FEATURE_NAMES = [
    "width", "height", "area", "aspect_ratio", "viewport_area_ratio", "is_above_fold",
    "font_size", "font_weight_num", "opacity", "z_index_norm", "border_radius",
    "wcag_contrast_ratio", "sibling_area_ratio", "sibling_contrast_diff", "is_primary_button_color",
    "is_button_or_link", "is_checkbox_prechecked", "has_close_icon_shape",
]
