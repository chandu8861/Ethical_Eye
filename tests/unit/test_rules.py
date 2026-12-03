"""
Unit tests for Ethical Eye detection rules.
"""
import pytest
from backend.detection.rules import (
    PreselectedCheckboxRule,
    AsymmetricButtonsRule,
    ConfirmshamingRule,
    CountdownTimerRule,
    ScarcityCueRule,
    SocialProofPressureRule,
    HiddenCancellationRule,
    run_rule_detection
)

def test_preselected_checkbox_rule():
    rule = PreselectedCheckboxRule()
    
    # Deceptive marketing checkbox preselected
    elem_deceptive = {
        "tag_name": "input",
        "type": "checkbox",
        "checked": True,
        "required": False,
        "text": "Send me promotional partner offers and weekly newsletter",
        "selector": "#opt-in-checkbox"
    }
    res = rule.evaluate(elem_deceptive)
    assert res is not None
    assert res.pattern_category == "sneaking_and_hidden_costs"
    assert res.pattern_subtype == "preselected_checkbox"
    
    # Required terms and conditions checkbox (non-deceptive)
    elem_valid = {
        "tag_name": "input",
        "type": "checkbox",
        "checked": True,
        "required": True,
        "text": "I agree to Terms of Service",
        "selector": "#terms"
    }
    assert rule.evaluate(elem_valid) is None

def test_asymmetric_buttons_rule():
    rule = AsymmetricButtonsRule()
    elem_subdued = {
        "tag_name": "button",
        "text": "Reject All",
        "contrast_ratio": 2.1,
        "font_size": 10.0,
        "opacity": 0.5,
        "selector": "#reject-btn"
    }
    res = rule.evaluate(elem_subdued)
    assert res is not None
    assert res.pattern_category == "interface_interference"
    assert res.pattern_subtype == "asymmetric_buttons"

def test_confirmshaming_rule():
    rule = ConfirmshamingRule()
    elem_shame = {
        "tag_name": "a",
        "text": "No thanks, I hate saving money",
        "selector": ".decline-link"
    }
    res = rule.evaluate(elem_shame)
    assert res is not None
    assert res.pattern_category == "confirmshaming"
    assert res.severity == "high"

def test_countdown_timer_rule():
    rule = CountdownTimerRule()
    elem_timer = {
        "tag_name": "div",
        "class_name": "deal-timer-countdown",
        "text": "Flash deal ends in 04:19 remaining!",
        "selector": ".timer-container"
    }
    res = rule.evaluate(elem_timer)
    assert res is not None
    assert res.pattern_category == "false_urgency"

def test_scarcity_cue_rule():
    rule = ScarcityCueRule()
    elem_scarcity = {
        "tag_name": "p",
        "text": "Hurry, only 2 left in stock!",
        "selector": ".stock-warning"
    }
    res = rule.evaluate(elem_scarcity)
    assert res is not None
    assert res.pattern_category == "false_scarcity"

def test_social_proof_rule():
    rule = SocialProofPressureRule()
    elem_social = {
        "tag_name": "div",
        "text": "24 people are viewing this right now",
        "selector": "#live-viewers"
    }
    res = rule.evaluate(elem_social)
    assert res is not None
    assert res.pattern_category == "social_proof"

def test_hidden_cancellation_rule():
    rule = HiddenCancellationRule()
    elem_cancel = {
        "tag_name": "span",
        "text": "x",
        "width": 10.0,
        "height": 10.0,
        "contrast_ratio": 1.5,
        "opacity": 0.3,
        "selector": ".close-icon"
    }
    res = rule.evaluate(elem_cancel)
    assert res is not None
    assert res.pattern_category == "obstruction"

def test_cancellation_obstruction_rule():
    from backend.detection.rules import CancellationObstructionRule
    rule = CancellationObstructionRule()
    elem = {
        "tag_name": "p",
        "text": "To cancel your subscription, please call our support line at 1-800-555-0199.",
        "selector": ".cancel-terms"
    }
    res = rule.evaluate(elem)
    assert res is not None
    assert res.pattern_category == "obstruction"
    assert res.pattern_subtype == "cancellation_barrier"

def test_visual_misdirection_rule():
    from backend.detection.rules import VisualMisdirectionRule
    rule = VisualMisdirectionRule()
    elem = {
        "tag_name": "button",
        "class_name": "ad-unit fake-download",
        "text": "DOWNLOAD NOW (Ad)",
        "selector": "#ad-cta"
    }
    res = rule.evaluate(elem)
    assert res is not None
    assert res.pattern_category == "misdirection"
    assert res.pattern_subtype == "disguised_action"

def test_disguised_ad_rule():
    from backend.detection.rules import DisguisedAdRule
    rule = DisguisedAdRule()
    elem = {
        "tag_name": "div",
        "class_name": "ad-container sponsored-outbrain",
        "text": "Sponsored Stories: Recommended for you by our partners",
        "selector": ".sponsored-card"
    }
    res = rule.evaluate(elem)
    assert res is not None
    assert res.pattern_category == "misdirection"
    assert res.pattern_subtype == "disguised_ads"

def test_strikethrough_pricing_rule():
    from backend.detection.rules import StrikethroughPricingRule
    rule = StrikethroughPricingRule()
    elem = {
        "tag_name": "span",
        "class_name": "property-price strikethrough",
        "text": "2 nights ₹ 13,552 ₹ 12,197 Save on stays",
        "has_strikethrough": True,
        "selector": ".price-card"
    }
    res = rule.evaluate(elem)
    assert res is not None
    assert res.pattern_category == "price_comparison_prevention"
    assert res.pattern_subtype == "strikethrough_reference_pricing"

def test_social_proof_rating_rule():
    from backend.detection.rules import SocialProofRatingRule
    rule = SocialProofRatingRule()
    elem = {
        "tag_name": "div",
        "class_name": "review-badge genius",
        "text": "8.3 Very good 1,873 reviews",
        "selector": ".rating-box"
    }
    res = rule.evaluate(elem)
    assert res is not None
    assert res.pattern_category == "social_proof"
    assert res.pattern_subtype == "review_and_activity_pressure"
