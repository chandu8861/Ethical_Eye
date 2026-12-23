"""
Unit tests for the zero-token rule-based summarizer.
"""
import pytest

from backend.detection.summarizer import build_summary

MAKING_FINDINGS = [
    {
        "pattern_category": "false_urgency",
        "severity": "high",
        "confidence": 0.9,
        "evidence": [{"type": "text", "value": "Offer ends in 02:14 remaining", "source": "DOM"}],
    },
    {
        "pattern_category": "false_urgency",
        "severity": "medium",
        "confidence": 0.8,
        "evidence": [{"type": "text", "value": "Only 2 left", "source": "DOM"}],
    },
    {
        "pattern_category": "privacy_manipulation",
        "severity": "high",
        "confidence": 0.85,
        "evidence": [{"type": "text", "value": "Accept All", "source": "cookie banner"}],
    },
]


def test_summary_clean_page():
    summary = build_summary([], 0.0, "low")
    assert summary["executive_verdict"].startswith("Clean & Transparent")
    assert summary["findings_count"] == 0
    assert summary["per_category_counts"] == []
    assert summary["modality_agreement"]["total_findings"] == 0


def test_summary_per_category_rollup():
    summary = build_summary(MAKING_FINDINGS, 72.0, "high", site_class="shopping")
    assert summary["findings_count"] == 3
    cats = {c["category"]: c for c in summary["per_category_counts"]}
    assert cats["false_urgency"]["count"] == 2
    assert cats["false_urgency"]["max_severity"] == "high"
    assert cats["privacy_manipulation"]["count"] == 1
    assert summary["risk_score"] == 72.0
    assert summary["risk_level"] == "high"


def test_summary_executive_verdict_high_risk():
    summary = build_summary(MAKING_FINDINGS, 80.0, "high", site_class="shopping")
    assert "High Risk" in summary["executive_verdict"]
    assert "shopping page" in summary["executive_verdict"]
    assert "false urgency" in summary["executive_verdict"]


def test_summary_modality_agreement():
    summary = build_summary(MAKING_FINDINGS, 50.0, "medium")
    ma = summary["modality_agreement"]
    assert ma["total_findings"] == 3
    assert "agreement_percent" in ma
    assert "unique_detector_signals" in ma


def test_summary_consumer_checklist():
    summary = build_summary(MAKING_FINDINGS, 50.0, "medium")
    assert len(summary["consumer_action_checklist"]) == 2
    assert any("countdown" in t.lower() or "timer" in t.lower() for t in summary["consumer_action_checklist"])


def test_summary_runtime_under_5ms():
    import time

    t0 = time.perf_counter()
    for _ in range(100):
        build_summary(MAKING_FINDINGS, 50.0, "medium")
    elapsed_ms = (time.perf_counter() - t0) * 1000 / 100
    assert elapsed_ms < 5.0, f"summarizer too slow: {elapsed_ms:.2f} ms per call"
