"""
Ethical Eye - Zero-Token Rule-Based Summarizer.
Runs offline in < 5 ms with zero API calls and attaches to every ScanResponse.

Produces:
- Executive verdict (1-2 sentences, plain English)
- Per-category counts & severity rollup
- Modality agreement summary
- Consumer action checklist mapped to detected categories
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2}

CONSUMER_TIPS = {
    "false_urgency": "Ignore countdown timers; verify whether the deadline resets on refresh.",
    "false_scarcity": "Don't panic over 'low stock' claims—check actual inventory before buying.",
    "social_proof": "Treat viewer/purchase counters as marketing, not verified activity.",
    "confirmshaming": "Disregard guilt-tripping decline copy; opt out freely.",
    "forced_action": "Look for a guest or continue-without-account option.",
    "obstruction": "Online sign-up should have online cancellation; check consumer rights.",
    "sneaking_and_hidden_costs": "Inspect cart add-ons and fees before paying.",
    "hidden_fees": "Review the itemized total for late surcharges before checkout.",
    "misdirection": "Confirm you are clicking a site control, not a disguised ad.",
    "preselected_options": "Uncheck optional marketing or insurance boxes by default.",
    "price_comparison_prevention": "Compare the final price across competing vendors.",
    "trick_wording": "Read double-negative toggle wording carefully before checking.",
    "nagging": "Dismiss repeat popups; they often reappear to wear you down.",
    "disguised_advertisements": "Assume sponsored-looking content links to an external advertiser.",
    "bait_and_switch": "Verify the destination and terms before committing to a 'free' offer.",
    "intermediate_currency": "Convert coins/credits/tokens back to real money before purchasing.",
    "privacy_manipulation": "Choose Reject or Manage Preferences over Accept All.",
    "auto_renewal_fine_print": "Check renewal and cancellation terms near any subscribe button.",
    "fake_close_tiny_dismiss": "Look carefully for a close control in corners of modals.",
    "preselected_addon_switch": "Turn off optional insurance/protection toggles before paying.",
}


def _top_evidence(findings: List[Dict[str, Any]], category: str) -> str:
    for f in findings:
        if f.get("pattern_category") == category and f.get("evidence"):
            val = f["evidence"][0].get("value", "")
            return str(val)[:90]
    return ""


def build_summary(
    findings: List[Dict[str, Any]],
    risk_score: float,
    risk_level: str,
    site_class: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministic, zero-token summary built purely from detector findings."""
    count = len(findings)
    risk_score = float(risk_score or 0.0)

    # ---- Per-category counts & severity rollup ----
    cats: Dict[str, Dict[str, Any]] = {}
    for f in findings:
        cat = f.get("pattern_category", "dark_pattern")
        sev = (f.get("severity") or "medium").lower()
        entry = cats.setdefault(
            cat,
            {"category": cat, "count": 0, "max_severity": "low", "top_evidence": ""},
        )
        entry["count"] += 1
        if SEVERITY_ORDER.get(sev, 0) > SEVERITY_ORDER.get(entry["max_severity"], 0):
            entry["max_severity"] = sev
        if not entry["top_evidence"]:
            entry["top_evidence"] = _top_evidence([f], cat)
    per_category = sorted(cats.values(), key=lambda c: c["count"], reverse=True)

    # ---- Modality agreement ----
    multi = sum(1 for f in findings if len(f.get("evidence") or []) >= 2)
    agreement_pct = round((multi / count) * 100) if count else 0
    modalities = [f.get("detector", "") for f in findings]
    unique_modalities = len({m for m in modalities if m})

    # ---- Executive verdict ----
    cls = (site_class or "").replace("_", " ").strip()
    where = f" on {cls} page" if cls else ""
    if count == 0:
        verdict = (
            f"Clean & Transparent: No known deceptive interface patterns were identified"
            f"{where}. The layout complies with ethical consumer standards."
        )
    else:
        top_cats = [c["category"].replace("_", " ") for c in per_category[:3]]
        cat_str = ", ".join(top_cats)
        if risk_level == "high" or risk_score > 65:
            verdict = (
                f"High Risk ({int(round(risk_score))}/100){where}: {count} deceptive pattern(s) "
                f"involving {cat_str}. Exercise caution before confirming commitments or payments."
            )
        elif risk_level == "medium" or risk_score > 25:
            verdict = (
                f"Moderate Risk ({int(round(risk_score))}/100){where}: {count} pattern(s) "
                f"involving {cat_str}. Review terms independently of pressure prompts."
            )
        else:
            verdict = (
                f"Low Risk ({int(round(risk_score))}/100){where}: {count} minor cue(s) "
                f"involving {cat_str}. Standard caution is recommended."
            )

    # ---- Consumer action checklist ----
    checklist = [CONSUMER_TIPS.get(c["category"], "Review this element carefully before proceeding.") for c in per_category]

    return {
        "executive_verdict": verdict,
        "risk_score": round(risk_score, 1),
        "risk_level": risk_level,
        "findings_count": count,
        "per_category_counts": per_category,
        "modality_agreement": {
            "corroborated_findings": multi,
            "total_findings": count,
            "agreement_percent": agreement_pct,
            "unique_detector_signals": unique_modalities,
        },
        "consumer_action_checklist": checklist,
    }
