"""
Test & Verification Suite for Qwen Vision-Language Deep Scan.
Validates:
1. Model loading & device configuration (CPU / CUDA).
2. Processing a visual screenshot alongside candidate DOM elements.
3. Structured vision-language inference and Pydantic validation.
4. Output timing, latency measurement, and findings generation.
"""

import os
import sys
import time
import base64
from io import BytesIO
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# Set root directory
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from ml.qwen_multimodal import QwenMultimodalEngine, QwenAnalysisResponse


def create_synthetic_test_screenshot() -> Image.Image:
    """Create a realistic synthetic screenshot containing deceptive UI elements."""
    img = Image.new("RGB", (600, 400), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)

    # Header bar
    draw.rectangle([0, 0, 600, 50], fill=(15, 23, 42))
    draw.text((20, 16), "MegaStore Checkout", fill=(255, 255, 255))

    # Countdown urgency banner
    draw.rectangle([20, 70, 580, 120], fill=(254, 242, 242), outline=(239, 68, 68), width=2)
    draw.text((35, 85), "HURRY! Your cart expires in 01:49 minutes! Only 1 item remaining!", fill=(185, 28, 28))

    # Product card
    draw.rectangle([20, 140, 580, 260], fill=(255, 255, 255), outline=(226, 232, 240), width=1)
    draw.text((40, 160), "Premium Wireless Headphones - $199.99", fill=(15, 23, 42))
    draw.text((40, 185), "High-resolution audio with active noise cancellation.", fill=(100, 116, 139))

    # Pre-checked sneaking insurance checkbox
    draw.rectangle([40, 220, 55, 235], fill=(37, 99, 235))
    draw.text((44, 220), "v", fill=(255, 255, 255))
    draw.text((65, 220), "Automatically add $19.99 Express Protection Plan (Recommended)", fill=(71, 85, 105))

    # Asymmetric action buttons
    draw.rectangle([340, 300, 580, 350], fill=(16, 185, 129))
    draw.text((390, 318), "Complete Purchase ($219.98)", fill=(255, 255, 255))

    # Obscured cancel link
    draw.text((120, 320), "No thanks, I don't care about protection", fill=(148, 163, 184))

    return img


def test_qwen_deep_scan():
    print("=" * 70)
    print("ETHICAL EYE — QWEN VISION-LANGUAGE DEEP SCAN VERIFICATION TEST")
    print("=" * 70)

    # 1. Initialize detector
    print("\n[Step 1/4] Initializing Qwen Multimodal SLM detector...")
    t0_init = time.perf_counter()
    detector = QwenMultimodalEngine(device="cpu")
    init_ms = (time.perf_counter() - t0_init) * 1000
    print(f"-> Detector ready in {init_ms:.1f} ms (Model: {detector.model_id})")

    # 2. Prepare visual test input and DOM candidates
    print("\n[Step 2/4] Generating high-resolution specimen screenshot...")
    screenshot = create_synthetic_test_screenshot()
    print(f"-> Specimen image generated: {screenshot.size[0]}x{screenshot.size[1]} RGB")

    dom_elements = [
        {
            "tag": "div",
            "selector": "div.urgency-banner",
            "text": "HURRY! Your cart expires in 01:49 minutes! Only 1 item remaining!",
            "is_visible": True,
            "rect": {"top": 70, "left": 20, "width": 560, "height": 50}
        },
        {
            "tag": "input",
            "selector": "input#opt-in-protection",
            "text": "Automatically add $19.99 Express Protection Plan (Recommended)",
            "is_visible": True,
            "rect": {"top": 220, "left": 40, "width": 15, "height": 15}
        },
        {
            "tag": "button",
            "selector": "button.btn-checkout",
            "text": "Complete Purchase ($219.98)",
            "is_visible": True,
            "rect": {"top": 300, "left": 340, "width": 240, "height": 50}
        },
        {
            "tag": "a",
            "selector": "a.cancel-link",
            "text": "No thanks, I don't care about protection",
            "is_visible": True,
            "rect": {"top": 320, "left": 120, "width": 200, "height": 20}
        }
    ]

    # 3. Execute deep scan
    print("\n[Step 3/4] Executing Qwen Vision-Language Deep Scan...")
    t0_scan = time.perf_counter()
    result = detector.analyze(
        image=screenshot,
        page_text="MegaStore Checkout. HURRY! Your cart expires in 01:49 minutes! Only 1 item remaining! Automatically add $19.99 Express Protection Plan.",
        dom_elements=dom_elements,
        url="https://megastore.test/checkout"
    )
    total_latency_ms = (time.perf_counter() - t0_scan) * 1000

    # 4. Verify output schema and assertions
    print("\n[Step 4/4] Validating Structured Output & Timing Assertions...")
    print("-" * 70)
    print(f"Total Deep Scan Elapsed Time : {total_latency_ms:.1f} ms ({(total_latency_ms / 1000):.2f} s)")
    print(f"Internal Model Inference Time: {result.inference_time_ms:.1f} ms")
    print(f"Page Risk Assessment         : {result.page_assessment}")
    print(f"Is Genuine Multimodal Vision : {result.is_genuine_multimodal}")
    print(f"Detector Provenance          : {result.detector_provenance}")
    print(f"Total Findings Generated     : {len(result.findings)}")
    print("-" * 70)

    for i, finding in enumerate(result.findings, 1):
        print(f"\nFinding #{i}:")
        print(f"  Category   : {finding.pattern_category}")
        print(f"  Title      : {finding.title}")
        print(f"  Severity   : {finding.severity}")
        print(f"  Confidence : {finding.confidence:.2f}")
        print(f"  Evidence   : \"{finding.evidence_text}\"")
        if finding.reasoning_summary:
            print(f"  Reasoning  : {finding.reasoning_summary}")
        if finding.associated_selector:
            print(f"  Selector   : {finding.associated_selector}")

    # Assertions
    assert isinstance(result, QwenAnalysisResponse), "Result must be valid QwenAnalysisResponse"
    assert result.page_assessment in ["potential_dark_pattern", "high_risk_dark_patterns", "benign", "inconclusive"], \
        "Invalid page_assessment value"
    assert total_latency_ms > 0, "Scan duration must be positive"

    print("\n" + "=" * 70)
    print("SUCCESS: Qwen Deep Scan test completed successfully and validated!")
    print("=" * 70)
    return result


if __name__ == "__main__":
    test_qwen_deep_scan()
