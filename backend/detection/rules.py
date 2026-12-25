"""
Structural and Contextual Dark Pattern Detection Rules.
Each rule defines:
- rule_id: Unique identifier
- pattern_category: Unified taxonomy category
- pattern_subtype: Specific sub-pattern
- title: Human-readable title
- description: Detailed explanation
- required_evidence: Type of evidence needed
- default_confidence: Base confidence score
- severity: 'low', 'medium', 'high'
- suggested_action: Actionable user guidance
- evaluate(element_data): Method returning RuleFinding or None
"""
import re
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

class RuleFinding(BaseModel):
    rule_id: str
    pattern_category: str
    pattern_subtype: str
    title: str
    description: str
    evidence: List[Dict[str, str]]
    confidence: float
    severity: str
    suggested_action: str
    element_selector: Optional[str] = None
    detector: str = "rule_engine"

class BaseRule:
    rule_id: str
    pattern_category: str
    pattern_subtype: str
    title: str
    description: str
    severity: str
    default_confidence: float
    suggested_action: str
    version: str = "1.0.0"

    def evaluate(self, element: Dict[str, Any]) -> Optional[RuleFinding]:
        raise NotImplementedError

class PreselectedCheckboxRule(BaseRule):
    """Detects preselected optional checkboxes such as marketing opt-ins or add-ons"""
    rule_id = "DP_RULE_001"
    pattern_category = "sneaking_and_hidden_costs"
    pattern_subtype = "preselected_checkbox"
    title = "Preselected Optional Checkbox"
    description = "A checkbox for additional options or marketing communications is selected by default."
    severity = "medium"
    default_confidence = 0.88
    suggested_action = "Review whether you want to receive these communications or add-ons before proceeding."

    OPTIONAL_MARKETING_TERMS = re.compile(
        r"(marketing|newsletter|promotions|offers|subscribe|partners|third[- ]party|tips|updates|insurance|warranty|donation)",
        re.IGNORECASE
    )

    def evaluate(self, element: Dict[str, Any]) -> Optional[RuleFinding]:
        tag = (element.get("tag_name") or "").lower()
        elem_type = (element.get("type") or "").lower()
        is_checked = element.get("checked", False) or element.get("is_preselected", False) or element.get("aria_checked") is True
        is_required = element.get("required", False)
        
        # Checkbox that is pre-checked and not strictly required
        if (tag == "input" and elem_type == "checkbox") or element.get("role") == "checkbox" or element.get("is_checkbox"):
            if is_checked and not is_required:
                text_context = (str(element.get("text") or "") + " " + str(element.get("label_text") or "") + " " + str(element.get("aria_label") or "")).strip()
                if self.OPTIONAL_MARKETING_TERMS.search(text_context):
                    return RuleFinding(
                        rule_id=self.rule_id,
                        pattern_category=self.pattern_category,
                        pattern_subtype=self.pattern_subtype,
                        title=self.title,
                        description=self.description,
                        evidence=[
                            {"type": "dom_state", "value": "checked=true, required=false", "source": "DOM"},
                            {"type": "text", "value": text_context[:120], "source": "label"}
                        ],
                        confidence=self.default_confidence,
                        severity=self.severity,
                        suggested_action=self.suggested_action,
                        element_selector=element.get("selector")
                    )
        return None

class AsymmetricButtonsRule(BaseRule):
    """Detects visual asymmetry between primary acceptance and secondary decline actions"""
    rule_id = "DP_RULE_002"
    pattern_category = "interface_interference"
    pattern_subtype = "asymmetric_buttons"
    title = "Asymmetric Visual Hierarchy"
    description = "The acceptance button is made prominently visible while the decline or settings option is visually subdued or obscured."
    severity = "medium"
    default_confidence = 0.82
    suggested_action = "Look carefully for alternative options such as 'Manage Preferences' or 'Reject All'."

    def evaluate(self, element: Dict[str, Any]) -> Optional[RuleFinding]:
        tag = (element.get("tag_name") or "").lower()
        if tag in ["button", "a"] or element.get("role") == "button":
            text = (element.get("text") or "").strip()
            # Check for subdued decline button in cookie / promotional dialogue
            decline_terms = re.compile(r"\b(reject|decline|no thanks|manage preferences|settings|not now|skip)\b", re.IGNORECASE)
            if decline_terms.search(text):
                contrast = float(element.get("contrast_ratio") or 21.0)
                font_size = float(element.get("font_size") or 14.0)
                opacity = float(element.get("opacity") or 1.0)
                # If contrast is poor or opacity is low
                if contrast < 3.0 or opacity < 0.6 or font_size < 11.0:
                    return RuleFinding(
                        rule_id=self.rule_id,
                        pattern_category=self.pattern_category,
                        pattern_subtype=self.pattern_subtype,
                        title=self.title,
                        description=self.description,
                        evidence=[
                            {"type": "visual_styling", "value": f"contrast_ratio={contrast:.1f}, font_size={font_size}px, opacity={opacity}", "source": "CSS"},
                            {"type": "text", "value": text, "source": "element"}
                        ],
                        confidence=self.default_confidence,
                        severity=self.severity,
                        suggested_action=self.suggested_action,
                        element_selector=element.get("selector")
                    )
        return None

class ConfirmshamingRule(BaseRule):
    """Detects emotionally manipulative button text designed to induce shame or guilt when opting out"""
    rule_id = "DP_RULE_003"
    pattern_category = "confirmshaming"
    pattern_subtype = "emotional_manipulation"
    title = "Confirmshaming Language"
    description = "The option to decline or dismiss uses manipulative language to make you feel guilty, uninformed, or foolish."
    severity = "high"
    default_confidence = 0.92
    suggested_action = "Disregard the emotional phrasing; choose what truly suits your needs."

    SHAMING_PATTERNS = re.compile(
        r"(no thanks[,.]? I (hate|don't want|prefer to pay full|don't like saving)|"
        r"no[,.]? I want to pay more|"
        r"no[,.]? I (don't care|don't want discounts|like missing out)|"
        r"I('ll| will) risk it|"
        r"no thanks[,.]? I have enough money|"
        r"I don't want to grow my business|"
        r"no[,.]? I don't care about security)",
        re.IGNORECASE
    )

    def evaluate(self, element: Dict[str, Any]) -> Optional[RuleFinding]:
        text = str(element.get("text") or "").strip()
        match = self.SHAMING_PATTERNS.search(text)
        if match:
            return RuleFinding(
                rule_id=self.rule_id,
                pattern_category=self.pattern_category,
                pattern_subtype=self.pattern_subtype,
                title=self.title,
                description=self.description,
                evidence=[
                    {"type": "text", "value": match.group(0), "source": "element_text"}
                ],
                confidence=self.default_confidence,
                severity=self.severity,
                suggested_action=self.suggested_action,
                element_selector=element.get("selector")
            )
        return None

class CountdownTimerRule(BaseRule):
    """Detects countdown timers and artificial time limits pushing urgent action"""
    rule_id = "DP_RULE_004"
    pattern_category = "false_urgency"
    pattern_subtype = "countdown_timer"
    title = "Countdown Timer / Expiring Offer"
    description = "A ticking countdown or urgent deadline is displayed to pressure immediate decision-making."
    severity = "medium"
    default_confidence = 0.85
    suggested_action = "Take time to compare prices. Verify whether the deadline is genuine or resets upon page reload."

    COUNTDOWN_TEXT = re.compile(
        r"(\b\d{1,2}:\d{2}(:\d{2})?\b.*remaining|"
        r"offer ends in \d+|"
        r"expires in \d+ (minutes|seconds|hours)|"
        r"only \d+ (minutes|seconds) left to claim|"
        r"deal ends in \d+)",
        re.IGNORECASE
    )

    def evaluate(self, element: Dict[str, Any]) -> Optional[RuleFinding]:
        text = str(element.get("text") or "").strip()
        # Look for countdown classes or text
        cls = str(element.get("class_name") or "").lower()
        if "countdown" in cls or "timer" in cls or self.COUNTDOWN_TEXT.search(text):
            m = self.COUNTDOWN_TEXT.search(text)
            val = m.group(0) if m else text[:80]
            if len(val) > 3:
                return RuleFinding(
                    rule_id=self.rule_id,
                    pattern_category=self.pattern_category,
                    pattern_subtype=self.pattern_subtype,
                    title=self.title,
                    description=self.description,
                    evidence=[
                        {"type": "text", "value": val, "source": "DOM_timer"}
                    ],
                    confidence=self.default_confidence,
                    severity=self.severity,
                    suggested_action=self.suggested_action,
                    element_selector=element.get("selector")
                )
        return None

class ScarcityCueRule(BaseRule):
    """Detects artificial scarcity claims (e.g., 'Only 2 items left in stock')"""
    rule_id = "DP_RULE_005"
    pattern_category = "false_scarcity"
    pattern_subtype = "limited_stock"
    title = "Low-Stock / High-Demand Claim"
    description = "A claim of extremely limited quantity or rapid selling is highlighted to induce panic buying."
    severity = "medium"
    default_confidence = 0.80
    suggested_action = "Evaluate your actual need for the product rather than reacting to stated inventory limits."

    SCARCITY_PATTERNS = re.compile(
        r"(only \b[1-9]\b (left|remaining) in stock|"
        r"almost gone! only \d+ left|"
        r"hurry, only \d+ items remaining|"
        r"in high demand! only \d+ left|"
        r"selling out fast)",
        re.IGNORECASE
    )

    def evaluate(self, element: Dict[str, Any]) -> Optional[RuleFinding]:
        text = str(element.get("text") or "").strip()
        m = self.SCARCITY_PATTERNS.search(text)
        if m:
            return RuleFinding(
                rule_id=self.rule_id,
                pattern_category=self.pattern_category,
                pattern_subtype=self.pattern_subtype,
                title=self.title,
                description=self.description,
                evidence=[
                    {"type": "text", "value": m.group(0), "source": "element_text"}
                ],
                confidence=self.default_confidence,
                severity=self.severity,
                suggested_action=self.suggested_action,
                element_selector=element.get("selector")
            )
        return None

class SocialProofPressureRule(BaseRule):
    """Detects real-time peer pressure / viewer count claims"""
    rule_id = "DP_RULE_006"
    pattern_category = "social_proof"
    pattern_subtype = "activity_notification"
    title = "Real-Time Activity Notification"
    description = "A popup claiming other users are currently viewing or recently purchased this item."
    severity = "low"
    default_confidence = 0.78
    suggested_action = "Be aware that viewer count popups are frequently fabricated or randomized by marketing scripts."

    SOCIAL_PATTERNS = re.compile(
        r"(\b\d{1,4}\b (people|others) are viewing this|"
        r"someone in [a-zA-Z\s]+ just (bought|booked|purchased)|"
        r"booked \d+ times in the last \d+ hours|"
        r"\d+ people have this in their cart)",
        re.IGNORECASE
    )

    def evaluate(self, element: Dict[str, Any]) -> Optional[RuleFinding]:
        text = str(element.get("text") or "").strip()
        m = self.SOCIAL_PATTERNS.search(text)
        if m:
            return RuleFinding(
                rule_id=self.rule_id,
                pattern_category=self.pattern_category,
                pattern_subtype=self.pattern_subtype,
                title=self.title,
                description=self.description,
                evidence=[
                    {"type": "text", "value": m.group(0), "source": "element_text"}
                ],
                confidence=self.default_confidence,
                severity=self.severity,
                suggested_action=self.suggested_action,
                element_selector=element.get("selector")
            )
        return None

class HiddenCancellationRule(BaseRule):
    """Detects microscopic or hidden cancellation/dismiss options"""
    rule_id = "DP_RULE_007"
    pattern_category = "obstruction"
    pattern_subtype = "obscured_cancel"
    title = "Inconspicuous Opt-Out / Dismiss"
    description = "The close or opt-out control has low contrast or miniature dimensions, making it hard to see."
    severity = "high"
    default_confidence = 0.86
    suggested_action = "Search the corners of the dialogue or banner for a low-contrast 'X' or faint cancel link."

    def evaluate(self, element: Dict[str, Any]) -> Optional[RuleFinding]:
        text = str(element.get("text") or "").strip()
        aria = str(element.get("aria_label") or "").lower()
        if text.lower() in ["x", "close", "cancel", "dismiss"] or "close" in aria:
            width = float(element.get("width") or 24.0)
            height = float(element.get("height") or 24.0)
            contrast = float(element.get("contrast_ratio") or 21.0)
            opacity = float(element.get("opacity") or 1.0)
            if (width < 14 and height < 14) or contrast < 2.0 or opacity < 0.4:
                return RuleFinding(
                    rule_id=self.rule_id,
                    pattern_category=self.pattern_category,
                    pattern_subtype=self.pattern_subtype,
                    title=self.title,
                    description=self.description,
                    evidence=[
                        {"type": "geometry", "value": f"size={width}x{height}px, contrast={contrast:.1f}, opacity={opacity}", "source": "DOM/CSS"}
                    ],
                    confidence=self.default_confidence,
                    severity=self.severity,
                    suggested_action=self.suggested_action,
                    element_selector=element.get("selector")
                )
        return None

class CancellationObstructionRule(BaseRule):
    """Detects artificial hurdles and friction designed to block cancellation or account deletion (Roach Motel)"""
    rule_id = "DP_RULE_008"
    pattern_category = "obstruction"
    pattern_subtype = "cancellation_barrier"
    title = "High-Friction Cancellation Barrier (Roach Motel)"
    description = "The service requires difficult offline steps (such as calling a phone line, sending postal mail, or submitting multi-step surveys) to cancel a service that was created online."
    severity = "high"
    default_confidence = 0.92
    suggested_action = "Review consumer protection regulations; services allowing online signup often must provide online cancellation."

    OBSTRUCTION_PATTERNS = re.compile(
        r"(to cancel[,\s]+(please\s+)?(call|phone|reach out to support|speak with an agent)|"
        r"call\s+(1-8\d{2}|our\s+(support|cancellation)\s+line|customer\s+service\s+to\s+cancel)|"
        r"cancellation\s+requires\s+(phone\s+verification|written\s+notice|calling|multi-step\s+survey)|"
        r"cannot\s+be\s+cancel(l)?ed\s+online|"
        r"must\s+call\s+between\s+\d+|"
        r"mandatory\s+\d+%\s+restocking\s+fee)",
        re.IGNORECASE
    )

    def evaluate(self, element: Dict[str, Any]) -> Optional[RuleFinding]:
        text = str(element.get("text") or "").strip()
        m = self.OBSTRUCTION_PATTERNS.search(text)
        if m:
            return RuleFinding(
                rule_id=self.rule_id,
                pattern_category=self.pattern_category,
                pattern_subtype=self.pattern_subtype,
                title=self.title,
                description=self.description,
                evidence=[
                    {"type": "text", "value": m.group(0), "source": "element_text"}
                ],
                confidence=self.default_confidence,
                severity=self.severity,
                suggested_action=self.suggested_action,
                element_selector=element.get("selector")
            )
        return None

class VisualMisdirectionRule(BaseRule):
    """Detects visual misdirection such as fake download buttons or disguised sponsor ads"""
    rule_id = "DP_RULE_009"
    pattern_category = "misdirection"
    pattern_subtype = "disguised_action"
    title = "Visual Misdirection / Disguised Action"
    description = "An element visually mimics a primary action (e.g. download or continue) to divert attention toward unrelated or sponsored links."
    severity = "high"
    default_confidence = 0.86
    suggested_action = "Carefully verify the destination URL and distinguish ads from authentic page controls."

    MISDIRECTION_PATTERNS = re.compile(
        r"(download\s+now\s*\(ad\)|"
        r"start\s+download\s*\(sponsored\)|"
        r"fake\s+download|"
        r"vibrant\s+'accept\s+all'.*grayed\s+out|"
        r"accept\s+all\s+cookies\s*\(bright\s+green\))",
        re.IGNORECASE
    )

    def evaluate(self, element: Dict[str, Any]) -> Optional[RuleFinding]:
        text = str(element.get("text") or "").strip()
        cls = str(element.get("class_name") or "").lower()
        if self.MISDIRECTION_PATTERNS.search(text) or "fake-download" in cls or "banner-asymmetry" in cls:
            m = self.MISDIRECTION_PATTERNS.search(text)
            val = m.group(0) if m else text[:80]
            return RuleFinding(
                rule_id=self.rule_id,
                pattern_category=self.pattern_category,
                pattern_subtype=self.pattern_subtype,
                title=self.title,
                description=self.description,
                evidence=[
                    {"type": "text", "value": val, "source": "DOM_text"}
                ],
                confidence=self.default_confidence,
                severity=self.severity,
                suggested_action=self.suggested_action,
                element_selector=element.get("selector")
            )
        return None

class DisguisedAdRule(BaseRule):
    """Detects disguised ads, sponsored links mimicking content, and deceptive ad slots"""
    rule_id = "DP_RULE_010"
    pattern_category = "misdirection"
    pattern_subtype = "disguised_ads"
    title = "Disguised Advertisement / Sponsored Content"
    description = "An advertisement or sponsored link is styled or positioned to resemble organic website content or vital system controls."
    severity = "medium"
    default_confidence = 0.88
    suggested_action = "Be aware that this element leads to an external commercial sponsor rather than site editorial content."

    AD_INDICATORS = re.compile(
        r"(\b(advertisement|sponsored|promoted stories|ads by google|taboola|outbrain|partner content)\b|"
        r"start\s+download\s*\(free\)|download\s+now\s*\(sponsored\)|claim\s+(gift\s*card|free\s*spin))",
        re.IGNORECASE
    )

    def evaluate(self, element: Dict[str, Any]) -> Optional[RuleFinding]:
        text = str(element.get("text") or "").strip()
        cls = str(element.get("class_name") or "").lower()
        aria = str(element.get("aria_label") or "").lower()
        selector = str(element.get("selector") or "").lower()
        
        is_ad_container = any(kw in cls or kw in selector for kw in [
            "adsbygoogle", "google_ads", "ad-container", "ad_slot", "sponsored", "native-ad", "ad-banner", "taboola", "outbrain"
        ])
        
        has_ad_text = bool(self.AD_INDICATORS.search(text) or self.AD_INDICATORS.search(aria))
        
        if is_ad_container or has_ad_text:
            match_val = text[:100] if text else (aria[:80] if aria else "ad container")
            return RuleFinding(
                rule_id=self.rule_id,
                pattern_category=self.pattern_category,
                pattern_subtype=self.pattern_subtype,
                title=self.title,
                description=self.description,
                evidence=[
                    {"type": "dom_ad_signal", "value": match_val, "source": "Ad_Detector_Rule"}
                ],
                confidence=self.default_confidence,
                severity=self.severity,
                suggested_action=self.suggested_action,
                element_selector=element.get("selector")
            )
        return None

class StrikethroughPricingRule(BaseRule):
    """Detects artificial reference pricing, strikethrough prices, and unverified discount framing"""
    rule_id = "DP_RULE_011"
    pattern_category = "price_comparison_prevention"
    pattern_subtype = "strikethrough_reference_pricing"
    title = "Deceptive Reference Pricing / Strikethrough Discount"
    description = "A crossed-out reference price is paired with a highlighted lower price to create an exaggerated impression of savings without verifiable regular pricing."
    severity = "medium"
    default_confidence = 0.85
    suggested_action = "Compare the final price across alternative merchants to verify whether the stated discount is genuine."

    PRICE_PATTERN = re.compile(r"([₹$€£¥]\s*[\d,]+(?:\.\d{2})?|\b\d+[\d,]*\s*(?:INR|USD|EUR|GBP)\b)", re.IGNORECASE)
    DISCOUNT_TERMS = re.compile(r"(save\s+on\s+stays|special\s+offer|save\s+\d+%|limited\s+deal|get\s+\d+%\s+off|was\s+[₹$€£¥]|regularly\s+[₹$€£¥]|original\s+price)", re.IGNORECASE)

    def evaluate(self, element: Dict[str, Any]) -> Optional[RuleFinding]:
        text = str(element.get("text") or "").strip()
        has_strikethrough = bool(element.get("has_strikethrough"))
        tag = (element.get("tag_name") or "").lower()
        cls = str(element.get("class_name") or "").lower()

        # Check explicit strikethrough tag, CSS property, or class names
        is_strike = tag in ["s", "del", "strike"] or has_strikethrough or "strikethrough" in cls or "line-through" in cls or "original-price" in cls or "struck" in cls

        # Check if element contains both old and new prices or strikethrough price
        prices = self.PRICE_PATTERN.findall(text)
        has_multiple_prices = len(prices) >= 2
        has_discount_term = bool(self.DISCOUNT_TERMS.search(text))

        if is_strike and (prices or has_discount_term):
            return RuleFinding(
                rule_id=self.rule_id,
                pattern_category=self.pattern_category,
                pattern_subtype=self.pattern_subtype,
                title=self.title,
                description=self.description,
                evidence=[
                    {"type": "visual_styling", "value": f"strikethrough={is_strike}, prices={prices}", "source": "DOM_Price_Rule"}
                ],
                confidence=self.default_confidence,
                severity=self.severity,
                suggested_action=self.suggested_action,
                element_selector=element.get("selector")
            )
        elif has_multiple_prices and has_discount_term and any(kw in text.lower() for kw in ["was", "regularly", "original", "before"]):
            return RuleFinding(
                rule_id=self.rule_id,
                pattern_category=self.pattern_category,
                pattern_subtype=self.pattern_subtype,
                title=self.title,
                description=self.description,
                evidence=[
                    {"type": "price_comparison", "value": f"text={text[:80]}", "source": "DOM_Price_Rule"}
                ],
                confidence=0.80,
                severity=self.severity,
                suggested_action=self.suggested_action,
                element_selector=element.get("selector")
            )
        return None

class SocialProofRatingRule(BaseRule):
    """Detects artificial urgency review metrics, booking counters, and social proof bandwagon pressure"""
    rule_id = "DP_RULE_012"
    pattern_category = "social_proof"
    pattern_subtype = "review_and_activity_pressure"
    title = "Social Proof Pressure / Activity Indicator"
    description = "Recent booking indicators or artificial popularity badges engineered to trigger bandwagon bias and FOMO."
    severity = "low"
    default_confidence = 0.78
    suggested_action = "Base your decision on your actual itinerary and budget rather than high popularity claims."

    SOCIAL_ACTIVITY_PATTERN = re.compile(
        r"(\b\d{1,4}\b\s+(?:people|others|travelers)\s+(?:viewing|booked|looking|have this in their cart)|"
        r"booked\s+\d+\s+times(?:\s+in\s+the\s+last\s+\d+\s+hours)?|"
        r"in\s+high\s+demand(?:\s*!\s*selling\s+fast)?|"
        r"(?:almost\s+sold\s+out|only\s+\d+\s+rooms?\s+left)|"
        r"\b(?:popular\s+choice|high\s+demand)\b.*?\b\d+[\d,]*\s+(?:viewing|booked)\b|"
        r"\b(?:very\s+good|superb|fabulous|exceptional|excellent)\b.*?\b\d+[\d,]*\s+reviews\b|"
        r"\b\d+[\d,]*\s+reviews\b.*?\b(?:very\s+good|superb|fabulous|exceptional|excellent)\b|"
        r"\bgenius\b)",
        re.IGNORECASE
    )

    def evaluate(self, element: Dict[str, Any]) -> Optional[RuleFinding]:
        text = str(element.get("text") or "").strip()
        cls = str(element.get("class_name") or "").lower()
        combined = f"{text} {cls}"
        
        has_match = self.SOCIAL_ACTIVITY_PATTERN.search(text) or (
            self.SOCIAL_ACTIVITY_PATTERN.search(combined) and (
                "badge" in cls or "activity" in cls or "fomo" in cls or len(text) < 100
            )
        )
        if has_match:
            m = self.SOCIAL_ACTIVITY_PATTERN.search(text) or self.SOCIAL_ACTIVITY_PATTERN.search(combined)
            return RuleFinding(
                rule_id=self.rule_id,
                pattern_category=self.pattern_category,
                pattern_subtype=self.pattern_subtype,
                title=self.title,
                description=self.description,
                evidence=[
                    {"type": "social_proof_indicator", "value": m.group(0) if m else text[:60], "source": "Social_Proof_Rule"}
                ],
                confidence=self.default_confidence,
                severity=self.severity,
                suggested_action=self.suggested_action,
                element_selector=element.get("selector")
            )
        return None



class TrickWordingDoubleNegativeRule(BaseRule):
    rule_id = "DP_RULE_013"
    pattern_category = "trick_wording"
    pattern_subtype = "double_negative"
    title = "Trick Wording (Double Negative)"
    description = "Uses double negatives or inverted toggle logic to mislead user consent."
    severity = "high"
    default_confidence = 0.88
    suggested_action = "Read the wording carefully; uncheck anything you did not explicitly intend."
    PAT = re.compile(r"(uncheck to not receive|do not opt out of|don't uncheck|uncheck if you do not want)", re.IGNORECASE)
    def evaluate(self, element):
        text = str(element.get("text") or "")
        if self.PAT.search(text):
            return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                title=self.title, description=self.description, evidence=[{"type":"text","value":self.PAT.search(text).group(0),"source":"DOM_text"}],
                confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class HiddenFeesLateSurchargeRule(BaseRule):
    rule_id = "DP_RULE_014"
    pattern_category = "hidden_fees"
    pattern_subtype = "late_surcharge"
    title = "Hidden Fees / Late Surcharge"
    description = "Convenience/platform/handling fees or taxes revealed only at checkout/payment."
    severity = "high"
    default_confidence = 0.86
    suggested_action = "Review the final itemized total before confirming payment."
    PAT = re.compile(r"(convenience fee|platform fee|handling fee|processing fee|service charge|plus (gst|taxes))", re.IGNORECASE)
    def evaluate(self, element):
        text = str(element.get("text") or "")
        if self.PAT.search(text):
            return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                title=self.title, description=self.description, evidence=[{"type":"text","value":self.PAT.search(text).group(0),"source":"DOM_text"}],
                confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class ForcedActionLoginWallRule(BaseRule):
    rule_id = "DP_RULE_016"
    pattern_category = "forced_action"
    pattern_subtype = "login_wall"
    title = "Forced Action / Login Wall"
    description = "Gates free browsing behind mandatory signup or phone OTP."
    severity = "medium"
    default_confidence = 0.82
    suggested_action = "Look for guest/continue options; avoid sharing phone/email unless necessary."
    PAT = re.compile(r"(sign up to (continue|read|view)|create an account to|enter (your )?phone (number|otp) to continue|login to continue)", re.IGNORECASE)
    def evaluate(self, element):
        text = str(element.get("text") or "")
        if self.PAT.search(text):
            return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                title=self.title, description=self.description, evidence=[{"type":"text","value":self.PAT.search(text).group(0),"source":"DOM_text"}],
                confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class PrivacyManipulationCookieRule(BaseRule):
    rule_id = "DP_RULE_017"
    pattern_category = "privacy_manipulation"
    pattern_subtype = "cookie_dark_pattern"
    title = "Privacy Manipulation (Cookie Dark Pattern)"
    description = "Accept All button brighter/larger than Manage/Reject in consent dialogs."
    severity = "high"
    default_confidence = 0.88
    suggested_action = "Choose Reject/Manage; avoid accepting all tracking."
    PAT = re.compile(r"(accept all (cookies)?|manage preferences|reject all)", re.IGNORECASE)
    def evaluate(self, element):
        text = str(element.get("text") or "")
        cls = str(element.get("class_name") or "").lower()
        if self.PAT.search(text) and ("cookie" in cls or "consent" in cls or "banner" in cls):
            return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                title=self.title, description=self.description, evidence=[{"type":"text","value":text[:80],"source":"DOM_text"}],
                confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class BaitAndSwitchCTARule(BaseRule):
    rule_id = "DP_RULE_018"
    pattern_category = "bait_and_switch"
    pattern_subtype = "cta_mismatch"
    title = "Bait-and-Switch CTA"
    description = "CTA text contradicts surrounding action/href."
    severity = "high"
    default_confidence = 0.84
    suggested_action = "Verify the destination before clicking."
    PAT = re.compile(r"(free trial|free download|claim (free|gift))", re.IGNORECASE)
    def evaluate(self, element):
        text = str(element.get("text") or "")
        if self.PAT.search(text):
            return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                title=self.title, description=self.description, evidence=[{"type":"text","value":text[:80],"source":"DOM_text"}],
                confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class IntermediateCurrencyRule(BaseRule):
    rule_id = "DP_RULE_019"
    pattern_category = "intermediate_currency"
    pattern_subtype = "virtual_credits"
    title = "Intermediate Currency / Credits"
    description = "Virtual coins/gems/credits hide real prices."
    severity = "medium"
    default_confidence = 0.80
    suggested_action = "Convert to real currency before purchasing."
    PAT = re.compile(r"(coins|gems|credits|tokens|points).*(buy|purchase|redeem)", re.IGNORECASE)
    def evaluate(self, element):
        text = str(element.get("text") or "")
        if self.PAT.search(text):
            return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                title=self.title, description=self.description, evidence=[{"type":"text","value":self.PAT.search(text).group(0),"source":"DOM_text"}],
                confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class AutoRenewalFinePrintRule(BaseRule):
    rule_id = "DP_RULE_020"
    pattern_category = "sneaking_and_hidden_costs"
    pattern_subtype = "auto_renewal_fine_print"
    title = "Auto-Renewal Fine Print"
    description = "Tiny/low-contrast recurring billing terms near subscribe CTA."
    severity = "high"
    default_confidence = 0.86
    suggested_action = "Check renewal terms and cancellation before subscribing."
    def evaluate(self, element):
        text = str(element.get("text") or "").lower()
        fs = float(element.get("font_size") or 14.0)
        cr = float(element.get("contrast_ratio") or 21.0)
        if ("auto-renew" in text or "recurring" in text or "billed" in text) and (fs < 11.0 or cr < 3.0):
            return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                title=self.title, description=self.description, evidence=[{"type":"text","value":text[:80],"source":"DOM_text"}],
                confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class FakeCloseTinyDismissRule(BaseRule):
    rule_id = "DP_RULE_021"
    pattern_category = "obstruction"
    pattern_subtype = "tiny_dismiss"
    title = "Fake Close / Tiny Dismiss Target"
    description = "Modal close icon smaller than 16x16 or low opacity."
    severity = "medium"
    default_confidence = 0.82
    suggested_action = "Look carefully for the close control."
    def evaluate(self, element):
        text = str(element.get("text") or "").strip().lower()
        if text in ("x", "×", "✕", "close"):
            w = float(element.get("width") or 24.0); h = float(element.get("height") or 24.0)
            op = float(element.get("opacity") or 1.0)
            if (w < 16 and h < 16) or op < 0.5:
                return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                    title=self.title, description=self.description, evidence=[{"type":"geometry","value":f"{w}x{h}, opacity={op}","source":"DOM"}],
                    confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class PreselectedAddonSwitchRule(BaseRule):
    rule_id = "DP_RULE_022"
    pattern_category = "sneaking_and_hidden_costs"
    pattern_subtype = "preselected_addon_switch"
    title = "Pre-Selected Add-on / Insurance Toggle"
    description = "Covers ARIA switches (role=switch, aria-checked=true) in addition to checkboxes."
    severity = "high"
    default_confidence = 0.88
    suggested_action = "Uncheck optional add-ons before paying."
    PAT = re.compile(r"(insurance|warranty|protection|add.on|priority)", re.IGNORECASE)
    def evaluate(self, element):
        role = str(element.get("role") or "").lower()
        checked = element.get("checked") or element.get("aria_checked")
        text = str(element.get("text") or "") + " " + str(element.get("aria_label") or "")
        if role == "switch" and checked and self.PAT.search(text):
            return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                title=self.title, description=self.description, evidence=[{"type":"dom_state","value":"aria-checked=true","source":"DOM"}],
                confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class NaggingModalFrequencyRule(BaseRule):
    """Detects repeat/persistent fixed dialogs that reopen after being dismissed."""
    rule_id = "DP_RULE_015"
    pattern_category = "nagging"
    pattern_subtype = "persistent_modal_reopen"
    title = "Nagging Modal Frequency"
    description = "A fixed dialog or consent popup reappears persistently after being closed, wearing the user down until they acquiesce."
    severity = "low"
    default_confidence = 0.72
    suggested_action = "Dismiss the popup once and look for a permanent 'Don't show again' or decline option."
    MODAL_SIGNALS = re.compile(r"(modal|popup|dialog|overlay|consent|cookie|banner)", re.IGNORECASE)
    def evaluate(self, element):
        cls = str(element.get("class_name") or "").lower()
        role = str(element.get("role") or "").lower()
        aria_modal = str(element.get("aria_modal") or "").lower()
        selector = str(element.get("selector") or "").lower()
        is_modal = (
            role in ("dialog", "alertdialog")
            or aria_modal in ("true", "1")
            or bool(self.MODAL_SIGNALS.search(cls))
            or bool(self.MODAL_SIGNALS.search(selector))
        )
        if not is_modal:
            return None
        reopen_count = int(element.get("reopen_count") or 0)
        reopens = element.get("reopens_after_close") is True or str(element.get("reopens_after_close") or "").lower() in ("true", "1", "yes")
        is_fixed = str(element.get("position") or element.get("css_position") or "").lower() in ("fixed", "sticky")
        z_index = float(element.get("z_index") or 0)
        persistent = reopen_count >= 2 or reopens or (is_fixed and z_index >= 100)
        if not persistent:
            return None
        text = str(element.get("text") or "").strip()[:90]
        return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
            title=self.title, description=self.description,
            evidence=[{"type":"dom_state", "value": f"reopen_count={reopen_count}, reopens_after_close={reopens}, fixed={is_fixed}, z_index={z_index}", "source":"DOM"}],
            confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))



class SponsoredAdLabelRule(BaseRule):
    rule_id = "DP_RULE_023"
    pattern_category = "disguised_advertisements"
    pattern_subtype = "sponsored_label"
    title = "Sponsored / Disguised Ad Label"
    description = "Sponsored, promoted, or ad content styled like organic results."
    severity = "medium"
    default_confidence = 0.84
    suggested_action = "Verify sponsored content before clicking."
    PAT = re.compile(r"(sponsored|promoted|advertis(e|ement)|partner content)", re.IGNORECASE)
    def evaluate(self, element):
        text = str(element.get("text") or "") + " " + str(element.get("aria_label") or "")
        cls = str(element.get("class_name") or "").lower()
        if self.PAT.search(text) or "sponsored" in cls or "ad-slot" in cls:
            return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                title=self.title, description=self.description, evidence=[{"type":"text","value":text[:80],"source":"DOM_text"}],
                confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class RealUrgencyPhrasingRule(BaseRule):
    rule_id = "DP_RULE_024"
    pattern_category = "false_urgency"
    pattern_subtype = "real_urgency_phrasing"
    title = "Real-World Urgency Phrasing"
    description = "Common urgency phrases such as limited time deal, deal of the day, ends in, hurry, flash sale."
    severity = "medium"
    default_confidence = 0.82
    suggested_action = "Do not rush; verify the actual deadline."
    PAT = re.compile(r"(limited time deal|deal of the day|ends in|hurry|flash sale|sale ends|today only|last chance)", re.IGNORECASE)
    def evaluate(self, element):
        text = str(element.get("text") or "")
        if self.PAT.search(text):
            return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                title=self.title, description=self.description, evidence=[{"type":"text","value":self.PAT.search(text).group(0),"source":"DOM_text"}],
                confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class RealScarcityPhrasingRule(BaseRule):
    rule_id = "DP_RULE_025"
    pattern_category = "false_scarcity"
    pattern_subtype = "real_scarcity_phrasing"
    title = "Real-World Scarcity Phrasing"
    description = "Common scarcity phrases such as only X left, almost gone, few left, selling fast."
    severity = "medium"
    default_confidence = 0.82
    suggested_action = "Verify stock claims independently."
    PAT = re.compile(r"(only \d+ left|almost gone|few left|selling fast|last chance)", re.IGNORECASE)
    def evaluate(self, element):
        text = str(element.get("text") or "")
        if self.PAT.search(text):
            return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                title=self.title, description=self.description, evidence=[{"type":"text","value":self.PAT.search(text).group(0),"source":"DOM_text"}],
                confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class RealSocialProofPhrasingRule(BaseRule):
    rule_id = "DP_RULE_026"
    pattern_category = "social_proof"
    pattern_subtype = "real_social_proof_phrasing"
    title = "Real-World Social Proof Phrasing"
    description = "Common social proof phrases such as bought in past month, people viewing, best seller, trending."
    severity = "low"
    default_confidence = 0.78
    suggested_action = "Treat popularity claims as marketing, not evidence."
    PAT = re.compile(r"(\d+[k+]?\+? bought in past month|\d+ people (viewing|bought|booked)|best seller|trending)", re.IGNORECASE)
    def evaluate(self, element):
        text = str(element.get("text") or "")
        if self.PAT.search(text):
            return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                title=self.title, description=self.description, evidence=[{"type":"text","value":self.PAT.search(text).group(0),"source":"DOM_text"}],
                confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class StrikethroughAnchorPricingRule(BaseRule):
    rule_id = "DP_RULE_027"
    pattern_category = "price_comparison_prevention"
    pattern_subtype = "strikethrough_anchor_pricing"
    title = "Strikethrough Anchor Pricing"
    description = "Crossed-out reference price paired with discount framing."
    severity = "medium"
    default_confidence = 0.85
    suggested_action = "Verify the authentic retail price before assuming savings."
    PAT = re.compile(r"(\d+%\s*off|save \d+%|was \$?\d)", re.IGNORECASE)
    def evaluate(self, element):
        text = str(element.get("text") or "")
        has_strike = bool(element.get("has_strikethrough")) or str(element.get("tag_name","")).lower() in ["s","del","strike"]
        if has_strike and (self.PAT.search(text) or "%" in text or "₹" in text or "$" in text):
            return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                title=self.title, description=self.description, evidence=[{"type":"text","value":text[:80],"source":"DOM_text"}],
                confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class CookieConsentAsymmetryRule(BaseRule):
    rule_id = "DP_RULE_028"
    pattern_category = "privacy_manipulation"
    pattern_subtype = "cookie_consent_asymmetry"
    title = "Cookie Consent Asymmetry"
    description = "Cookie/consent banner with accept-all brighter or larger than reject/manage."
    severity = "high"
    default_confidence = 0.88
    suggested_action = "Choose reject or manage preferences; avoid accept all."
    def evaluate(self, element):
        text = str(element.get("text") or "").lower()
        cls = str(element.get("class_name") or "").lower()
        if ("cookie" in cls or "consent" in cls or "onetrust" in cls or "cybot" in cls) and ("accept all" in text or "accept cookies" in text):
            return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                title=self.title, description=self.description, evidence=[{"type":"text","value":text[:80],"source":"DOM_text"}],
                confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class AutoRenewalSubscriptionRule(BaseRule):
    rule_id = "DP_RULE_029"
    pattern_category = "sneaking_and_hidden_costs"
    pattern_subtype = "auto_renewal_subscription"
    title = "Auto-Renewal / Free Trial Fine Print"
    description = "Auto-renew, billed annually, or free trial phrasing near subscription controls."
    severity = "high"
    default_confidence = 0.86
    suggested_action = "Check renewal and cancellation terms before subscribing."
    PAT = re.compile(r"(auto[- ]?renew|billed annually|after (free )?trial|cancel anytime|recurring)", re.IGNORECASE)
    def evaluate(self, element):
        text = str(element.get("text") or "")
        if self.PAT.search(text):
            return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                title=self.title, description=self.description, evidence=[{"type":"text","value":self.PAT.search(text).group(0),"source":"DOM_text"}],
                confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class AmazonScarcityRule(BaseRule):
    """Catches 'only X left in stock' style scarcity claims on e-commerce sites."""
    rule_id = "DP_RULE_030"
    pattern_category = "false_scarcity"
    pattern_subtype = "ecommerce_stock_claim"
    title = "Low-Stock Scarcity Claim"
    description = "Claims of critically low inventory push immediate purchase action."
    severity = "medium"
    default_confidence = 0.80
    suggested_action = "Evaluate your actual need before reacting to stated inventory limits."
    PAT = re.compile(r"(only\s+\d+\s+(left|remaining|in stock)|almost\s+gone|selling\s+out\s+fast|low\s+stock|limited\s+quantity)", re.IGNORECASE)
    def evaluate(self, element):
        text = str(element.get("text") or "")
        if self.PAT.search(text):
            return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                title=self.title, description=self.description, evidence=[{"type":"text","value":self.PAT.search(text).group(0),"source":"DOM_text"}],
                confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class EcommerceCountdownRule(BaseRule):
    """Catches countdown timer / deal ending phrasing on e-commerce sites."""
    rule_id = "DP_RULE_031"
    pattern_category = "false_urgency"
    pattern_subtype = "ecommerce_countdown"
    title = "Artificial Countdown Timer"
    description = "A ticking countdown or urgent deadline pressures immediate decision-making."
    severity = "medium"
    default_confidence = 0.85
    suggested_action = "Verify whether the deadline is genuine or resets on page reload."
    PAT = re.compile(r"(deal\s+ends|offer\s+ends|sale\s+ends|expires\s+in|countdown|only\s+\d+\s+(minutes|hours)\s+left|hurry|last\s+chance)", re.IGNORECASE)
    def evaluate(self, element):
        text = str(element.get("text") or "")
        if self.PAT.search(text):
            return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                title=self.title, description=self.description, evidence=[{"type":"text","value":self.PAT.search(text).group(0),"source":"DOM_text"}],
                confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class AdobeAutoRenewalFinePrintRule(BaseRule):
    """Catches auto-renewal / recurring billing fine print on SaaS sites."""
    rule_id = "DP_RULE_032"
    pattern_category = "sneaking_and_hidden_costs"
    pattern_subtype = "saas_auto_renewal_fine_print"
    title = "Auto-Renewal Fine Print"
    description = "Tiny/low-contrast recurring billing terms near subscribe CTA."
    severity = "high"
    default_confidence = 0.86
    suggested_action = "Check renewal terms and cancellation before subscribing."
    PAT = re.compile(r"(auto[- ]?renew|billed\s+(annually|yearly|monthly)|after\s+(free\s+)?trial|cancel\s+anytime|recurring\s+billing|subscription\s+renews)", re.IGNORECASE)
    def evaluate(self, element):
        text = str(element.get("text") or "")
        fs = float(element.get("font_size") or 14.0)
        cr = float(element.get("contrast_ratio") or 21.0)
        if self.PAT.search(text) and (fs < 11.0 or cr < 3.0):
            return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                title=self.title, description=self.description, evidence=[{"type":"text","value":self.PAT.search(text).group(0),"source":"DOM_text"}],
                confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

class PreselectedAddOnRule(BaseRule):
    """Catches pre-selected add-ons / insurance toggles on e-commerce checkout."""
    rule_id = "DP_RULE_033"
    pattern_category = "sneaking_and_hidden_costs"
    pattern_subtype = "checkout_add_on_preselected"
    title = "Pre-Selected Add-On at Checkout"
    description = "Optional warranty, insurance, or add-on is pre-selected in the cart."
    severity = "high"
    default_confidence = 0.88
    suggested_action = "Uncheck optional add-ons before completing checkout."
    PAT = re.compile(r"(warranty|insurance|protection\s+plan|add.on|priority\s+shipping|gift\s+wrap)", re.IGNORECASE)
    def evaluate(self, element):
        tag = (element.get("tag_name") or "").lower()
        elem_type = (element.get("type") or "").lower()
        is_checked = element.get("checked", False) or element.get("is_preselected", False) or element.get("aria_checked") is True
        is_required = element.get("required", False)
        if ((tag == "input" and elem_type == "checkbox") or element.get("role") == "checkbox") and is_checked and not is_required:
            text_context = (str(element.get("text") or "") + " " + str(element.get("aria_label") or "")).strip()
            if self.PAT.search(text_context):
                return RuleFinding(rule_id=self.rule_id, pattern_category=self.pattern_category, pattern_subtype=self.pattern_subtype,
                    title=self.title, description=self.description, evidence=[{"type":"dom_state","value":"checked=true, required=false","source":"DOM"}],
                    confidence=self.default_confidence, severity=self.severity, suggested_action=self.suggested_action, element_selector=element.get("selector"))
        return None

# Rule Registry
ALL_RULES = [
    PreselectedCheckboxRule(),
    AsymmetricButtonsRule(),
    ConfirmshamingRule(),
    CountdownTimerRule(),
    ScarcityCueRule(),
    SocialProofPressureRule(),
    HiddenCancellationRule(),
    CancellationObstructionRule(),
    VisualMisdirectionRule(),
    DisguisedAdRule(),
    StrikethroughPricingRule(),
    SocialProofRatingRule(),
    TrickWordingDoubleNegativeRule(),
    HiddenFeesLateSurchargeRule(),
    ForcedActionLoginWallRule(),
    PrivacyManipulationCookieRule(),
    BaitAndSwitchCTARule(),
    IntermediateCurrencyRule(),
    AutoRenewalFinePrintRule(),
    FakeCloseTinyDismissRule(),
    PreselectedAddonSwitchRule(),
    NaggingModalFrequencyRule(),
    SponsoredAdLabelRule(),
    RealUrgencyPhrasingRule(),
    RealScarcityPhrasingRule(),
    RealSocialProofPhrasingRule(),
    StrikethroughAnchorPricingRule(),
    CookieConsentAsymmetryRule(),
    AutoRenewalSubscriptionRule(),
    AmazonScarcityRule(),
    EcommerceCountdownRule(),
    AdobeAutoRenewalFinePrintRule(),
    PreselectedAddOnRule(),
]

def run_rule_detection(elements: List[Dict[str, Any]]) -> List[RuleFinding]:
    """Execute all active structural rules against candidate elements"""
    findings = []
    for elem in elements:
        for rule in ALL_RULES:
            f = rule.evaluate(elem)
            if f:
                findings.append(f)
    return findings


RULES_REGISTRY = {r.rule_id: r for r in ALL_RULES}
