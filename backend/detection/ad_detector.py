"""
Ethical Eye - Dedicated Advertisement & Disguised Control Detection Module.
Identifies commercial ad slots, sponsored native units, and deceptive ad patterns:
1. Google AdSense / Ad Exchange units (ins.adsbygoogle, doubleclick iframes, data-ad-client).
2. Native advertising widgets (Taboola, Outbrain, Criteo, Revcontent, Sponsored Recommendations).
3. Deceptive 'Fake Download' or 'Disguised Action' controls masquerading as system buttons.
4. Camouflaged affiliate content and partner promotions lacking prominent labeling.
"""
import re
from typing import Dict, Any, Optional, List
from backend.detection.rules import RuleFinding

# Comprehensive regular expressions for sponsored content & disguised controls
AD_TEXT_PATTERNS = re.compile(
    r"(\b(advertisement|sponsored|promoted stories|promoted by|promoted link|ads by google|taboola|outbrain|criteo|partner content|affiliate link|adchoices|paid post|special promotion)\b|"
    r"\b(start\s+download|download\s+now|play\s+now|claim\s+prize|click\s+to\s+install)\s*\(?(ad|sponsored)?\)?|"
    r"fake\s+download|click\s+here\s+to\s+download\s*\(free\))",
    re.IGNORECASE
)

# Ad network identifiers in classes, IDs, attributes, and tags
AD_NETWORK_KEYWORDS = [
    "adsbygoogle", "google_ads", "ad-container", "ad_slot", "ad-banner", "ad-wrapper",
    "ad-unit", "ad_unit", "native-ad", "native_ad", "taboola", "outbrain", "criteo",
    "revcontent", "mgid", "sponsored-content", "sponsored_post", "promoted-item",
    "doubleclick", "ad-placement", "adbox", "advertorial"
]

DECEPTIVE_DOWNLOAD_PATTERNS = re.compile(
    r"(\b(download\s+(now|free|here|app)|start\s+download|install\s+now|open\s+file|update\s+player)\b)",
    re.IGNORECASE
)

class AdvertisementDetector:
    """
    Analyzes UI elements to identify commercial advertising containers
    and detect disguised/manipulative ad formats.
    """
    
    @classmethod
    def analyze_element(cls, elem: Dict[str, Any]) -> Optional[RuleFinding]:
        """
        Evaluate a single DOM element for advertising signatures.
        Returns a RuleFinding if the element is identified as an ad or disguised ad.
        """
        text = str(elem.get("text") or "").strip()
        cls_name = str(elem.get("class_name") or "").lower()
        aria = str(elem.get("aria_label") or "").lower()
        selector = str(elem.get("selector") or "").lower()
        tag = (elem.get("tag_name") or "").lower()
        
        # Check explicit ad container markers
        is_ad_tag = tag in ["ins", "aside"] and ("adsbygoogle" in cls_name or "ad" in cls_name)
        matched_network = next((kw for kw in AD_NETWORK_KEYWORDS if kw in cls_name or kw in selector), None)
        has_ad_text = bool(AD_TEXT_PATTERNS.search(text) or AD_TEXT_PATTERNS.search(aria))
        
        # Check for deceptive fake download / disguised action
        is_download_action = bool(DECEPTIVE_DOWNLOAD_PATTERNS.search(text))
        is_disguised_download = is_download_action and (matched_network is not None or "ad" in cls_name or "sponsored" in text.lower())
        
        if is_disguised_download:
            return RuleFinding(
                rule_id="DP_AD_001",
                pattern_category="disguised_advertisements",
                pattern_subtype="fake_download_button",
                title="Disguised Download Button / Ad Action",
                description="This button mimics an authentic site download or installation control, but directs the user to an external advertiser.",
                evidence=[
                    {"type": "disguised_control", "value": f"text='{text[:70]}', network='{matched_network or 'commercial_ad'}'", "source": "Ad_Detector_Engine"}
                ],
                confidence=0.92,
                severity="high",
                suggested_action="Do not click this button. Look for authentic download links in the site's primary content area.",
                element_selector=elem.get("selector")
            )
            
        if is_ad_tag or matched_network or has_ad_text:
            # Differentiate disguised ad from transparent ad
            is_disguised = (
                "native" in (cls_name or "") or
                "promoted stories" in text.lower() or
                "taboola" in cls_name or
                "outbrain" in cls_name or
                (matched_network is not None and not has_ad_text and tag in ["a", "button", "div"])
            )
            
            category = "disguised_advertisements" if is_disguised else "disguised_advertisements"
            subtype = "native_sponsored_widget" if is_disguised else "commercial_ad_slot"
            title = "Disguised Native Ad / Sponsored Unit" if is_disguised else "Advertisement / Sponsored Content Unit"
            desc = (
                "A paid promotional story or commercial recommendation formatted to blend seamlessly into organic site editorial content."
                if is_disguised else
                "Commercial display advertisement or sponsored placement identified on the page."
            )
            
            ev_value = text[:90] if text else (aria[:80] if aria else f"container={matched_network or 'ad_slot'}")
            
            return RuleFinding(
                rule_id="DP_AD_002",
                pattern_category=category,
                pattern_subtype=subtype,
                title=title,
                description=desc,
                evidence=[
                    {"type": "ad_network_signature", "value": ev_value, "source": "Ad_Detector_Engine"},
                    {"type": "network_identifier", "value": matched_network or "display_ad", "source": "DOM_Attribute"}
                ],
                confidence=0.89 if is_disguised else 0.82,
                severity="medium" if is_disguised else "low",
                suggested_action="Be aware this content is funded by an external sponsor rather than the site's editorial staff.",
                element_selector=elem.get("selector")
            )
            
        return None

    @classmethod
    def scan_elements(cls, elements: List[Dict[str, Any]]) -> List[RuleFinding]:
        """Scan a batch of DOM elements for advertising and disguised units"""
        results = []
        for el in elements:
            finding = cls.analyze_element(el)
            if finding:
                results.append(finding)
        return results
