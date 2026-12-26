"""
Unified Evidence Fusion, Scoring, and Inference Pipeline for Ethical Eye (Phase 2 Enhanced).
Integrates:
1. Structural DOM & CSS Detection Rules
2. Optimized Text Classifier (Word + Char FeatureUnion with Decision Thresholds)
3. Optimized UI-Element Classifier (Geometry, Contrast, Action Cues with Tuned Thresholds)
4. Qwen Multimodal SLM (Second-Stage Visual Reasoning & Grounded Explanation)
5. Multi-Signal Hybrid Evidence Fusion Layer (Noisy-OR with Cross-Signal Discount)
6. Calibrated Page Risk Score Calculation (0 - 100)
7. High-Precision vs High-Recall Operating Modes
"""
import os
import sys
import json
import uuid
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.detection.rules import run_rule_detection, RuleFinding
from backend.detection.ad_detector import AdvertisementDetector
from backend.detection.ui_features import extract_ui_features
from backend.detection.visual_opencv import analyze_screenshot as ocv_analyze_screenshot
from backend.detection.visual_yolo import analyze_screenshot_yolo
from backend.detection.local_vlm import analyze_with_local_vlm
from backend.detection.summarizer import build_summary as build_summarizer_summary
from ml.qwen_multimodal import qwen_multimodal_engine
from ml.nvidia_vision import nvidia_vision_engine
from backend.version import __version__ as _VERSION

# Preferred Phase 2 / Phase 3 optimized model directories with baseline fallbacks
TEXT_HF_DIR = ROOT_DIR / "models" / "text_hf_optimized"
TEXT_OPT_DIR = ROOT_DIR / "models" / "text_optimized"
TEXT_BASE_DIR = ROOT_DIR / "models" / "text_baseline"
UI_OPT_DIR = ROOT_DIR / "models" / "ui_element_optimized"
UI_BASE_DIR = ROOT_DIR / "models" / "ui_element"

class HFSentenceEmbedder:
    """Lightweight, on-demand sentence embedding extractor using Hugging Face all-MiniLM-L6-v2."""
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self._cache: Dict[str, np.ndarray] = {}

    def _ensure_loaded(self):
        if self.model is None:
            import torch
            from transformers import AutoTokenizer, AutoModel
            logger.info("Initializing Hugging Face embedding pipeline: %s", self.model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.eval()

    def get_embedding(self, text: str) -> np.ndarray:
        t_clean = text.strip()
        if not t_clean:
            return np.zeros((1, 384), dtype=np.float32)
        if t_clean in self._cache:
            return self._cache[t_clean]

        self._ensure_loaded()
        import torch
        with torch.no_grad():
            inputs = self.tokenizer(
                [t_clean],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            )
            outputs = self.model(**inputs)
            token_embeddings = outputs[0]
            attention_mask = inputs["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * attention_mask, 1)
            sum_mask = torch.clamp(attention_mask.sum(1), min=1e-9)
            emb = (sum_embeddings / sum_mask).cpu().numpy().astype(np.float32)

        if len(self._cache) < 2000:
            self._cache[t_clean] = emb
        return emb

# Severity weights
SEVERITY_WEIGHTS = {
    "low": 10.0,
    "medium": 25.0,
    "high": 45.0
}

# 19 Dark Pattern Taxonomy Plain-English Definitions
TAXONOMY_DEFINITIONS = {
    "false_urgency": "Pressures consumers into immediate action using artificial or exaggerated countdown timers, expiring offers, and deadlines.",
    "false_scarcity": "Creates artificial fear of missing out by claiming inventory or availability is critically low without verifiable supply limits.",
    "social_proof": "Manufactures peer pressure through recent activity counters, high-demand claims, or popularity badges.",
    "confirmshaming": "Manipulates the decline or opt-out button with emotionally coercive, guilt-inducing, or derogatory copy.",
    "forced_action": "Requires consumers to perform an unrelated action (e.g., share contacts, create account) to access standard functionality.",
    "obstruction": "Imposes artificial barriers, complex navigation, or offline phone requirements (Roach Motel) to cancel or opt out.",
    "sneaking": "Adds hidden fees, pre-ticked add-ons, or auto-renewing subscriptions into the consumer's cart without explicit consent.",
    "sneaking_and_hidden_costs": "Conceals true purchase totals through stealth service fees, drip pricing, or unexpected checkout additions.",
    "misdirection": "Uses visual contrast, color asymmetry, or confusing layout cues to divert user attention away from choices beneficial to them.",
    "preselected_options": "Pre-ticks optional checkboxes or marketing consent by default, exploiting passive user inertia.",
    "roach_motel": "Makes it effortless to subscribe or sign up, but deliberately difficult or convoluted to cancel.",
    "price_comparison_prevention": "Obscures price transparency using crossed-out anchor reference prices, bundled items, or non-standard metric pricing.",
    "hidden_costs": "Withholds full price disclosures until the final checkout step, preventing fair cost comparison.",
    "trick_wording": "Employs confusing double negatives, convoluted phrasing, or inverted toggle logic to mislead consumer choices.",
    "nagging": "Repeatedly pesters the user with popups, banners, or prompts to accept an offer after they have previously declined.",
    "disguised_advertisements": "Styles commercial advertisements, sponsored content, or affiliate links to resemble organic editorial content or site controls.",
    "bait_and_switch": "Promises one outcome (e.g., free access, advertised rate) and switches terms after user commitment.",
    "intermediate_currency": "Converts real money into tokens, gems, or credits to obscure the actual financial cost of purchases.",
    "emotional_steering": "Uses loaded psychological triggers or fear-inducing rhetoric to steer choices toward company preferences."
}

def build_explanation_details(category: str, title: str, text_or_el: str, evidence_summary: str, suggested_action: str) -> Dict[str, Any]:
    cat_clean = category.lower().strip()
    cat_def = TAXONOMY_DEFINITIONS.get(cat_clean, "Manipulative design technique engineered to influence consumer decision-making against their best interest.")
    
    why_map = {
        "false_urgency": "This element artificially accelerates decision-making by creating false urgency without verifiable time constraints.",
        "false_scarcity": "This element exploits loss aversion by claiming critically low stock or rapid depletion to force an immediate purchase.",
        "confirmshaming": "The opt-out choice uses emotionally manipulative language to induce guilt or shame if you decline.",
        "obstruction": "The service creates intentional friction or barriers to prevent users from easily cancelling, unsubscribing, or leaving.",
        "disguised_advertisements": "Commercial advertisements or sponsored affiliate placements are styled to look like authentic site navigation or content.",
        "sneaking_and_hidden_costs": "Additional costs, recurring memberships, or optional items are quietly slipped in without explicit informed consent.",
        "preselected_options": "Marketing or recurring options are checked by default, taking advantage of default bias and passive agreement.",
        "price_comparison_prevention": "Strikethrough reference prices or confusing bundling obscure the authentic market value and baseline cost.",
        "social_proof": "High-pressure activity indicators and bandwagon cues push users to conform to synthetic peer popularity."
    }
    why_flagged = why_map.get(cat_clean, f"This element exhibits characteristics of manipulative or coercive interface design ({cat_clean.replace('_', ' ')}).")
    
    return {
        "what_was_detected": text_or_el[:120] if text_or_el else title,
        "what_detected": text_or_el[:120] if text_or_el else title,
        "why_flagged": why_flagged,
        "category_definition": cat_def,
        "evidence_summary": evidence_summary[:160],
        "consumer_action": suggested_action,
        "consumer_advisory": suggested_action
    }

# Category Base Harm Factor
CATEGORY_HARM = {
    "confirmshaming": "high",
    "obstruction": "high",
    "sneaking": "high",
    "sneaking_and_hidden_costs": "high",
    "hidden_fees": "high",
    "forced_action": "high",
    "false_urgency": "medium",
    "false_scarcity": "medium",
    "interface_interference": "medium",
    "misleading_button_hierarchy": "high",
    "misdirection": "medium",
    "privacy_manipulation": "high",
    "social_proof": "low",
    "trick_wording": "medium",
    "nagging": "low",
    "disguised_advertisements": "medium",
    "bait_and_switch": "high",
    "price_comparison_prevention": "medium",
    "intermediate_currency": "medium",
    "other": "low",
    "non_deceptive": "low",
    "non_deceptive_controls": "low",
    "insufficient_evidence": "low"
}

class EthicalEyeInferenceEngine:
    def __init__(self):
        self.hf_embedder = None
        self.text_vectorizer = None
        self.text_binary_clf = None
        self.text_multiclass_clf = None
        self.text_threshold_config = {}
        
        self.ui_preprocessor = None
        self.ui_binary_clf = None
        self.ui_multiclass_clf = None
        self.ui_threshold_config = {}
        
        self.load_models()

    def load_models(self):
        """Safely load available optimized ML models with baseline fallback"""
        # 1. Text Model Loading (Priority: Hugging Face all-MiniLM-L6-v2 -> TF-IDF optimized -> Baseline)
        if (TEXT_HF_DIR / "binary_model.joblib").exists():
            try:
                self.text_binary_clf = joblib.load(TEXT_HF_DIR / "binary_model.joblib")
                if (TEXT_HF_DIR / "multiclass_model.joblib").exists():
                    self.text_multiclass_clf = joblib.load(TEXT_HF_DIR / "multiclass_model.joblib")
                if (TEXT_HF_DIR / "threshold_config.json").exists():
                    with open(TEXT_HF_DIR / "threshold_config.json", "r", encoding="utf-8") as f:
                        self.text_threshold_config = json.load(f)
                self.hf_embedder = HFSentenceEmbedder()
                logger.info("Loaded Hugging Face all-MiniLM-L6-v2 semantic text classifier from %s", TEXT_HF_DIR)
            except Exception as e:
                logger.warning("Could not load Hugging Face text model: %s", e)
        
        # Always ensure text_vectorizer fallback is loaded for compatibility
        text_dir = TEXT_OPT_DIR if (TEXT_OPT_DIR / "vectorizer.joblib").exists() else TEXT_BASE_DIR
        vec_name = "vectorizer.joblib" if (text_dir / "vectorizer.joblib").exists() else "tfidf_vectorizer.joblib"
        if (text_dir / vec_name).exists():
            try:
                self.text_vectorizer = joblib.load(text_dir / vec_name)
            except Exception as e:
                logger.warning("Could not load TF-IDF vectorizer: %s", e)

        # 1b. Load optimized text classifier and thresholds
        if (text_dir / "binary_model.joblib").exists():
            try:
                self.text_binary_clf = joblib.load(text_dir / "binary_model.joblib")
                if (text_dir / "multiclass_model.joblib").exists():
                    self.text_multiclass_clf = joblib.load(text_dir / "multiclass_model.joblib")
                if (text_dir / "threshold_config.json").exists():
                    with open(text_dir / "threshold_config.json", "r", encoding="utf-8") as f:
                        self.text_threshold_config = json.load(f)
                logger.info("Loaded optimized text classifier from %s", text_dir)
            except Exception as e:
                logger.warning("Could not load optimized text classifier: %s", e)

        # 2. UI Element Model Loading
        ui_dir = UI_OPT_DIR if (UI_OPT_DIR / "ui_preprocessor.joblib").exists() else UI_BASE_DIR
        try:
            if (ui_dir / "ui_preprocessor.joblib").exists() and (ui_dir / "ui_binary_model.joblib").exists():
                self.ui_preprocessor = joblib.load(ui_dir / "ui_preprocessor.joblib")
                self.ui_binary_clf = joblib.load(ui_dir / "ui_binary_model.joblib")
                logger.info("Loaded enhanced UI element model from %s", ui_dir)
            if (ui_dir / "ui_multiclass_model.joblib").exists():
                self.ui_multiclass_clf = joblib.load(ui_dir / "ui_multiclass_model.joblib")

            ui_meta_path = ui_dir / "ui_model_metadata.json"
            if ui_meta_path.exists():
                with open(ui_meta_path, "r", encoding="utf-8") as f:
                    self.ui_threshold_config = json.load(f).get("thresholds", {})
        except Exception as e:
            logger.warning("Could not load UI element model: %s", e)

    def get_text_threshold(self, mode: str = "balanced") -> float:
        if mode == "high_precision":
            return float(self.text_threshold_config.get("high_precision_threshold", 0.85))
        elif mode == "high_recall":
            return float(self.text_threshold_config.get("high_recall_threshold", 0.15))
        return float(self.text_threshold_config.get("default_threshold", 0.65))

    def get_ui_threshold(self, mode: str = "balanced") -> float:
        if mode == "high_precision":
            return float(self.ui_threshold_config.get("high_precision", 0.35))
        elif mode == "high_recall":
            return float(self.ui_threshold_config.get("high_recall", 0.12))
        return float(self.ui_threshold_config.get("default", 0.28))

    def predict_text(self, text: str, mode: str = "balanced") -> Dict[str, Any]:
        """Classify isolated text string with calibrated operating threshold"""
        if not text or not text.strip() or not self.text_binary_clf:
            return {"is_deceptive": 0, "confidence": 0.0, "category": "non_deceptive",
                    "threshold_used": self.get_text_threshold(mode)}
            
        t_lower = text.lower().strip()
        
        # Standard benign UI / e-commerce / educational false-positive whitelist for short buttons and labels
        is_short_label = len(t_lower) <= 35
        benign_patterns = [
            "add to cart", "buy now", "save to wishlist", "customer reviews", "customer ratings",
            "free shipping", "free delivery", "order summary", "item details", "product details",
            "in stock", "out of stock", "specifications", "description", "view more", "show more",
            "filter", "sort by", "price: low to high", "price: high to low", "search",
            "log in", "sign up", "my account", "help center", "privacy policy", "terms of service",
            "run code", "submit code", "submit solution", "practice problem", "editorial",
            "time complexity", "space complexity", "data structures", "algorithms",
            "binary search", "dynamic programming", "difficulty:", "accuracy:",
            "points:", "compile", "test cases", "suggest improvement", "read article",
            "previous article", "next article", "topic tags", "company tags",
            "contribute", "comments", "discussions", "documentation", "overview",
            "c++", "python", "java", "javascript", "solve problem",
            "save", "standard", "large", "small", "medium", "learn more", "read more",
            "view all", "show all", "get started", "contact us", "about us", "home",
            "navigation", "menu", "footer", "header", "search results", "related articles",
            "references", "external links", "see also", "contents", "navigation menu",
            "jump up to", "citation needed", "wikipedia", "encyclopedia", "article",
            "main page", "talk", "read", "edit", "view history", "search"
        ]
        deceptive_cues = [
            "expire", "hurry", "countdown", "only", "left", "cancel requires", "no thanks",
            "hate saving", "prefer to pay full", "auto-renew", "recurring fee", "sponsored",
            "advertisement", "free spin", "gift card", "claim offer", "flash sale", "limited"
        ]
        if is_short_label and any(b in t_lower for b in benign_patterns) and not any(k in t_lower for k in deceptive_cues):
            return {
                "is_deceptive": 0,
                "confidence": 0.0,
                "category": "non_deceptive",
                "threshold_used": self.get_text_threshold(mode)
            }

        threshold = self.get_text_threshold(mode)

        if self.hf_embedder:
            try:
                emb = self.hf_embedder.get_embedding(text)
                prob = float(self.text_binary_clf.predict_proba(emb)[0, 1])
                is_dec = 1 if prob >= threshold else 0
                cat = "non_deceptive"
                if is_dec and self.text_multiclass_clf:
                    cat = str(self.text_multiclass_clf.predict(emb)[0])
                return {
                    "is_deceptive": is_dec,
                    "confidence": round(prob, 4),
                    "category": cat,
                    "threshold_used": threshold
                }
            except Exception as e:
                logger.warning("HF text inference error: %s", e)

        if self.text_vectorizer:
            try:
                vec = self.text_vectorizer.transform([text])
                prob = float(self.text_binary_clf.predict_proba(vec)[0, 1])
                is_dec = 1 if prob >= threshold else 0
                cat = "non_deceptive"
                if is_dec and self.text_multiclass_clf:
                    cat = str(self.text_multiclass_clf.predict(vec)[0])
                return {
                    "is_deceptive": is_dec,
                    "confidence": round(prob, 4),
                    "category": cat,
                    "threshold_used": threshold
                }
            except Exception as e:
                logger.warning("TF-IDF text inference error: %s", e)

        return {"is_deceptive": 0, "confidence": 0.0, "category": "non_deceptive"}

    def predict_ui_element(self, element: Dict[str, Any], mode: str = "balanced") -> Dict[str, Any]:
        """Classify element using structured DOM, geometry, and style attributes"""
        if not self.ui_preprocessor or not self.ui_binary_clf:
            return {"is_deceptive": 0, "confidence": 0.0, "category": "non_deceptive"}
            
        t = str(element.get("text", "")).lower().strip()
        w = max(0.0, min(2000.0, float(element.get("width", 0.0))))
        h = max(0.0, min(2000.0, float(element.get("height", 0.0))))
        area = w * h
        log_area = float(np.log1p(area))
        aspect_ratio = min(50.0, w / (h + 1e-4))
        screen_cov = min(1.0, area / (1920.0 * 1080.0))
        font_size = float(element.get("font_size", 14.0))
        cr = float(element.get("contrast_ratio", 21.0))
        is_low_contrast = 1.0 if cr < 3.0 else 0.0
        is_extreme_low = 1.0 if cr < 1.5 else 0.0

        etype = (str(element.get("tag_name") or "") + " " + str(element.get("element_type") or "")).lower()
        is_btn = 1.0 if any(k in etype for k in ["button", "btn"]) or element.get("is_button") or element.get("role") == "button" else 0.0
        is_inp = 1.0 if "input" in etype or element.get("is_input") else 0.0
        is_lnk = 1.0 if "a" in etype.split() or "link" in etype else 0.0
        is_chk = 1.0 if any(k in etype for k in ["check", "radio"]) or element.get("is_checkbox") else 0.0
        is_txt = 1.0 if any(k in etype for k in ["p", "span", "h1", "h2", "h3", "h4", "h5", "h6", "label"]) else 0.0
        is_mod = 1.0 if any(k in etype for k in ["modal", "popup", "dialog", "banner", "overlay"]) else 0.0

        text_len = float(min(len(t), 300))
        has_urg = 1.0 if any(k in t for k in ["hurry", "limited", "left", "only", "expire", "fast", "sale", "quick", "countdown"]) else 0.0
        has_cs = 1.0 if any(k in t for k in ["no thanks", "hate", "miss", "prefer", "later", "skip", "lose", "full price"]) else 0.0
        has_fee = 1.0 if any(k in t for k in ["fee", "tax", "charge", "service", "delivery", "shipping", "auto", "protect", "insurance"]) else 0.0
        has_act = 1.0 if any(k in t for k in ["agree", "continue", "confirm", "accept", "submit", "join", "buy", "order", "checkout"]) else 0.0

        threshold = self.get_ui_threshold(mode)

        # Build the exact schema expected by the optimized UI preprocessor
        try:
            etype_clean = (str(element.get("element_type") or element.get("tag_name") or "")).lower()
            df_base = pd.DataFrame([{
                "text": t,
                "element_type": etype_clean,
                "width": w, "height": h, "area": area, "log_area": log_area,
                "aspect_ratio": aspect_ratio, "font_size": font_size,
                "contrast_ratio": cr, "is_low_contrast": is_low_contrast,
                "is_button": is_btn, "is_input": is_inp, "is_link": is_lnk,
                "is_checkbox": is_chk, "is_text": is_txt,
                "has_urgency_kw": has_urg, "has_confirmshame_kw": has_cs,
                "has_fee_kw": has_fee, "has_action_kw": has_act
            }])
            X = self.ui_preprocessor.transform(df_base)
            prob = float(self.ui_binary_clf.predict_proba(X)[0, 1])
            is_dec = 1 if prob >= threshold else 0
            cat = "non_deceptive"
            if is_dec and self.ui_multiclass_clf:
                cat = str(self.ui_multiclass_clf.predict(X)[0])
            return {
                "is_deceptive": is_dec,
                "confidence": round(prob, 4),
                "category": cat,
                "threshold_used": threshold
            }
        except Exception as e:
            logger.warning("Error predicting UI element: %s", e)
        return {"is_deceptive": 0, "confidence": 0.0, "category": "non_deceptive",
                "threshold_used": self.get_text_threshold(mode)}

    def run_stage_1_textual_nlp(
        self,
        elements: List[Dict[str, Any]],
        text_blocks: Optional[List[Dict[str, Any]]] = None,
        mode: str = "balanced"
    ) -> tuple[List[Dict[str, Any]], float]:
        """
        Stage 1: Textual Analysis using NLP & Semantic Rules.
        Evaluates extracted page text blocks, paragraphs, and element text copy.
        """
        import time
        t0 = time.perf_counter()
        findings = []
        seen_texts = set()

        candidates = []
        if text_blocks:
            for tb in text_blocks:
                t = str(tb.get("text", "")).strip()
                if t and len(t) > 3 and t not in seen_texts:
                    seen_texts.add(t)
                    candidates.append({
                        "text": t,
                        "selector": tb.get("selector", ""),
                        "tag_name": tb.get("tag_name", "p"),
                        "source": "page_text_block"
                    })

        # Evaluate textual rules first so rule-matched selectors are always preserved
        rule_findings = run_rule_detection(elements)
        text_rules = {
            f.element_selector: f for f in rule_findings if f.element_selector and f.pattern_category in [
                "confirmshaming", "false_urgency", "false_scarcity", "social_proof", "obstruction", "trick_wording"
            ]
        }

        stage1_cues = [
            "expire", "hurry", "countdown", "only", "left", "cancel", "no thanks",
            "hate saving", "prefer to pay full", "auto-renew", "recurring", "sponsored",
            "advertisement", "free spin", "gift card", "claim offer", "flash sale", "limited",
            "ends in", "last chance", "deal", "discount", "save", "offer"
        ]

        for el in elements:
            t = str(el.get("text", "")).strip()
            sel = el.get("selector", "")
            if not t or len(t) <= 3 or t in seen_texts:
                continue
            words = t.split()
            t_lower = t.lower()
            # If short label (< 3 words), only analyze if it has a deceptive cue word or matched a rule
            if len(words) < 3 and sel not in text_rules and not any(k in t_lower for k in stage1_cues):
                continue

            seen_texts.add(t)
            candidates.append({
                "text": t,
                "selector": sel,
                "tag_name": el.get("tag_name", "span"),
                "source": "dom_element_text"
            })

        for cand in candidates:
            text = cand["text"]
            sel = cand["selector"]
            rule_match = text_rules.get(sel)
            text_pred = self.predict_text(text, mode=mode)
            
            is_flagged = (rule_match is not None) or (text_pred and text_pred["is_deceptive"] == 1)
            if not is_flagged:
                continue
            # Skip news/informational content about dark patterns (not actual dark patterns on the page)
            news_terms = ["ftc takes action", "ftc sues", "lawsuit", "regulator", "enforcement action", "takes action against", "fines", "penalty", "settlement", "class action"]
            t_lower = text.lower()
            if any(term in t_lower for term in news_terms):
                continue
            # Never include non_deceptive category as a finding
            if text_pred and text_pred.get("category") == "non_deceptive":
                continue
            # Minimum confidence threshold for text NLP findings
            if text_pred and text_pred.get("confidence", 0) < 0.90 and not rule_match:
                continue

            if rule_match:
                cat = rule_match.pattern_category
                subtype = rule_match.pattern_subtype
                title = rule_match.title
                desc = rule_match.description
                action = rule_match.suggested_action
                conf = rule_match.confidence
                ev = rule_match.evidence
            else:
                cat = text_pred["category"]
                subtype = f"nlp_text_{cat}"
                title = f"Deceptive Copy ({cat.replace('_', ' ').title()})"
                desc = f"NLP textual analysis identified manipulative framing associated with {cat.replace('_', ' ')}."
                action = "Carefully review terms and claims before agreeing."
                conf = text_pred["confidence"]
                ev = [{"type": "text_snippet", "value": text[:100], "source": "NLP Text Model"}]

            exp_details = build_explanation_details(cat, title, text, f"Confidence {conf:.0%} • {cat}", action)
            findings.append({
                "finding_id": f"text_{uuid.uuid4().hex[:10]}",
                "pattern_category": cat,
                "pattern_subtype": subtype,
                "title": title,
                "description": desc,
                "evidence": ev,
                "element_selector": sel,
                "confidence": round(conf, 3),
                "severity": CATEGORY_HARM.get(cat, "medium"),
                "detector": "Hugging Face Semantic NLP (all-MiniLM-L6-v2)" if self.hf_embedder else "Text NLP (TF-IDF Ensemble)",
                "stage": "stage_1_text",
                "model_provenance": "Hugging Face Semantic NLP (all-MiniLM-L6-v2)" if self.hf_embedder else "Text NLP (TF-IDF Ensemble)",
                "suggested_action": action,
                "explanation_details": exp_details,
                "needs_review": conf < 0.82,
                "status": "detected"
            })

        latency = round((time.perf_counter() - t0) * 1000, 2)
        return findings, latency

    def run_stage_2_ui_structural(
        self,
        elements: List[Dict[str, Any]],
        mode: str = "balanced"
    ) -> tuple[List[Dict[str, Any]], float, int, dict]:
        """
        Stage 2: UI Element & Structural Analysis (including Advertisements).
        Analyzes interactive controls, geometry, contrast, and commercial ad slots.
        """
        import time
        t0 = time.perf_counter()
        findings = []

        # 1. Dedicated Advertisement & Disguised Action Detector
        t_ad_start = time.perf_counter()
        ad_findings = AdvertisementDetector.scan_elements(elements)
        ad_ms = round((time.perf_counter() - t_ad_start) * 1000, 2)
        ad_count = len(ad_findings)
        for af in ad_findings:
            ev_str = f"{af.evidence[0]['type']}: {af.evidence[0]['value']}" if af.evidence else "Ad slot detected"
            exp_details = build_explanation_details(
                af.pattern_category, af.title, f"Selector: {af.element_selector}",
                ev_str, af.suggested_action
            )
            findings.append({
                "finding_id": f"ui_ad_{uuid.uuid4().hex[:10]}",
                "pattern_category": af.pattern_category,
                "pattern_subtype": af.pattern_subtype,
                "title": af.title,
                "description": af.description,
                "evidence": af.evidence,
                "element_selector": af.element_selector,
                "confidence": af.confidence,
                "severity": af.severity,
                "detector": "Dedicated Ad & Sponsored Content Engine",
                "stage": "stage_2_ui",
                "model_provenance": "Dedicated Ad & Sponsored Content Engine",
                "suggested_action": af.suggested_action,
                "explanation_details": exp_details,
                "needs_review": False,
                "status": "detected"
            })

        # 2. Structural DOM Rules (Checkboxes, Asymmetry, Misdirection, Strikethrough, Rating badges)
        t_rules_start = time.perf_counter()
        rule_findings = run_rule_detection(elements)
        rules_ms = round((time.perf_counter() - t_rules_start) * 1000, 2)
        for rf in rule_findings:
            if rf.pattern_category in ["preselected_options", "sneaking_and_hidden_costs", "misdirection", "price_comparison_prevention", "social_proof", "nagging", "false_scarcity", "false_urgency"]:
                # Avoid exact duplicate selectors from ad engine
                if any(f["element_selector"] == rf.element_selector for f in findings if f.get("element_selector")):
                    continue
                ev_str = f"{rf.evidence[0]['type']}: {rf.evidence[0]['value']}" if rf.evidence else "DOM Rule Match"
                exp_details = build_explanation_details(
                    rf.pattern_category, rf.title, f"Selector: {rf.element_selector}",
                    ev_str, rf.suggested_action
                )
                findings.append({
                    "finding_id": f"ui_rule_{uuid.uuid4().hex[:10]}",
                    "rule_id": rf.rule_id,
                    "pattern_category": rf.pattern_category,
                    "pattern_subtype": rf.pattern_subtype,
                    "title": rf.title,
                    "description": rf.description,
                    "evidence": rf.evidence,
                    "element_selector": rf.element_selector,
                    "confidence": rf.confidence,
                    "severity": rf.severity,
                    "detector": "DOM Structural & Pricing Rule Engine",
                    "stage": "stage_2_ui",
                    "model_provenance": "DOM Structural & Pricing Rule Engine",
                    "suggested_action": rf.suggested_action,
                    "explanation_details": exp_details,
                    "needs_review": False,
                    "status": "detected"
                })

        # 3. UI Element GBT Model (Geometry & Contrast Analysis)
        t_ui_start = time.perf_counter()
        for el in elements:
            sel = el.get("selector", "")
            if not sel or any(f["element_selector"] == sel for f in findings if f.get("element_selector")):
                continue
            ui_pred = self.predict_ui_element(el, mode=mode)
            if ui_pred and ui_pred["is_deceptive"] == 1 and ui_pred.get("category") != "non_deceptive":
                cat = ui_pred["category"]
                title = f"Interface Interference ({cat.replace('_', ' ').title()})"
                desc = "Visual layout and contrast attributes indicate potential interface interference."
                action = "Inspect surrounding controls to verify equal prominence."
                conf = ui_pred["confidence"]
                ev = [
                    {"type": "geometry_and_contrast", "value": f"tag={el.get('tag_name')}, contrast={el.get('contrast_ratio', 21.0)}", "source": "UI Element GBT Model"}
                ]
                exp_details = build_explanation_details(cat, title, f"Selector: {sel}", f"Contrast: {el.get('contrast_ratio')}", action)
                findings.append({
                    "finding_id": f"ui_ml_{uuid.uuid4().hex[:10]}",
                    "pattern_category": cat,
                    "pattern_subtype": f"ui_{cat}",
                    "title": title,
                    "description": desc,
                    "evidence": ev,
                    "element_selector": sel,
                    "confidence": round(conf, 3),
                    "severity": CATEGORY_HARM.get(cat, "medium"),
                    "detector": "UI Element GBT Model",
                    "stage": "stage_2_ui",
                    "model_provenance": "UI Element GBT Model (Geometry & Contrast)",
                    "suggested_action": action,
                    "explanation_details": exp_details,
                    "needs_review": conf < 0.85,
                    "status": "detected"
                })

        ui_ms = round((time.perf_counter() - t_ui_start) * 1000, 2)
        latency = round((time.perf_counter() - t0) * 1000, 2)
        stage_latencies = {"ad_ms": ad_ms, "rules_ms": rules_ms, "ui_ms": ui_ms}
        return findings, latency, ad_count, stage_latencies

    def run_stage_3_visual(
        self,
        page_data: Dict[str, Any],
        screenshot: Optional[Any] = None,
        elements: Optional[List[Dict[str, Any]]] = None,
        mode: str = "balanced",
        vision_model: Optional[str] = "local_fast",
        pre_flagged_signals: Optional[List[Dict[str, Any]]] = None,
        cloud_opt_in: bool = False
    ) -> tuple[List[Dict[str, Any]], float, str]:
        """
        Stage 3: Visual Analysis using user-selected vision engine:
        - NVIDIA NIM Cloud Vision (Llama-3.2-11B, Llama-3.2-90B, or Nemotron-30B)
        - Local Qwen3.5-0.8B SLM (On-device CPU, ONLY when explicitly selected)
        - Visual Layout & Styling Heuristics (Instant DOM heuristics)
        """
        import time
        t0 = time.perf_counter()
        findings = []
        elements = elements or page_data.get("elements", [])
        chosen_engine = (vision_model or "local_fast").lower().strip()
        is_local = chosen_engine in ["local_qwen", "qwen", "local", "local_fast", "local_vlm", "yolo11n", "local_yolo"]
        active_model_name = "Visual Layout & Contrast Engine"

        if screenshot:
            combined_text = " ".join(str(e.get("text", "")) for e in elements if e.get("text"))
            page_title = page_data.get("title", "")
            
            if not is_local:
                # Cloud Vision inference (NVIDIA NIM or OpenRouter)
                is_or_model = "openrouter" in chosen_engine or "gemma" in chosen_engine
                provider_display = "OpenRouter" if is_or_model else "NVIDIA NIM"

                if nvidia_vision_engine.is_configured(chosen_engine):
                    try:
                        logger.info("Executing %s Visual Inference with model: %s", provider_display, chosen_engine)
                        res = nvidia_vision_engine.analyze_screenshot(
                            screenshot=screenshot,
                            dom_elements=elements,
                            page_text=combined_text,
                            page_title=page_title,
                            model_name=chosen_engine,
                            pre_flagged_signals=pre_flagged_signals
                        )
                        resolved_tag = res.get("model_name", chosen_engine)
                        actual_provider = res.get("provider", "openrouter" if is_or_model else "nvidia_nim")
                        actual_label = "OpenRouter" if actual_provider == "openrouter" else "NVIDIA NIM"
                        fo = res.get("failover")
                        fo_suffix = f" [Failover from {fo.get('original_model', chosen_engine)} (429 Rate Limit)]" if fo else ""
                        active_model_name = f"{actual_label} ({resolved_tag}){fo_suffix}"

                        for nf in res.get("findings", []):
                            cat = nf.get("pattern_category", "potential_dark_pattern")
                            title = nf.get("title", f"Visual Flag: {cat.replace('_', ' ').title()}")
                            exp_details = build_explanation_details(
                                cat, title, nf.get("evidence_text", ""),
                                f"Visual: {nf.get('visual_description', '')}",
                                "Review visual disclosures and verify choices independently."
                            )
                            findings.append({
                                "finding_id": f"vis_{actual_provider}_{uuid.uuid4().hex[:10]}",
                                "pattern_category": cat,
                                "pattern_subtype": f"visual_{cat}",
                                "title": title,
                                "description": nf.get("reasoning_summary", f"Detected by {actual_label} Vision AI."),
                                "evidence": [
                                    {"type": "visual_evidence", "value": nf.get("visual_description", ""), "source": active_model_name},
                                    {"type": "text_evidence", "value": nf.get("evidence_text", ""), "source": "Screenshot Inspection"}
                                ],
                                "element_selector": nf.get("associated_selector"),
                                "confidence": round(float(nf.get("confidence", 0.9)), 3),
                                "severity": nf.get("severity", "medium"),
                                "detector": f"{actual_label} Vision ({resolved_tag})",
                                "stage": "stage_3_visual",
                                "model_provenance": active_model_name,
                                "suggested_action": "Verify visual disclosures and pricing breakdown.",
                                "explanation_details": exp_details,
                                "needs_review": bool(nf.get("needs_review", False)),
                                "status": "detected"
                            })
                    except Exception as ex:
                        logger.warning("%s Vision call error: %s", provider_display, ex)
                        active_model_name = f"{provider_display} ({chosen_engine}) [Error: {str(ex)[:40]}]"
                else:
                    logger.warning("%s API key not configured for %s. Configure in Ethical Eye settings.", provider_display, chosen_engine)
                    active_model_name = f"{provider_display} ({chosen_engine}) [Unconfigured]"

            elif chosen_engine in ["local_qwen", "qwen", "local"]:
                # User EXPLICITLY selected Local Qwen SLM from dropdown
                logger.info("Running explicitly selected Local Qwen Multimodal SLM inference on CPU...")
                active_model_name = "Qwen3.5-0.8B Vision-Language SLM"
                qwen_res = qwen_multimodal_engine.analyze(
                    image=screenshot,
                    page_text=combined_text,
                    dom_elements=elements,
                    url=page_data.get("origin")
                )
                for qf in qwen_res.findings:
                    exp_details = build_explanation_details(
                        qf.pattern_category, qf.title, qf.evidence_text,
                        f"Visual: {qf.visual_description}", "Review visual context before taking action."
                    )
                    findings.append({
                        "finding_id": f"vis_qwen_{uuid.uuid4().hex[:10]}",
                        "pattern_category": qf.pattern_category,
                        "pattern_subtype": f"visual_{qf.pattern_category}",
                        "title": qf.title,
                        "description": qf.reasoning_summary,
                        "evidence": [
                            {"type": "visual_evidence", "value": qf.visual_description, "source": "Qwen Multimodal SLM"},
                            {"type": "text_evidence", "value": qf.evidence_text, "source": "Visual Scan"}
                        ],
                        "element_selector": qf.associated_selector,
                        "confidence": round(qf.confidence, 3),
                        "severity": qf.severity,
                        "detector": "Qwen3.5-0.8B Vision SLM",
                        "stage": "stage_3_visual",
                        "model_provenance": "Qwen3.5-0.8B Vision-Language SLM",
                        "suggested_action": "Verify visual disclosures and pricing breakdown.",
                        "explanation_details": exp_details,
                        "needs_review": qf.needs_review,
                        "status": "detected"
                    })

            elif chosen_engine == "local_fast":
                # Fast local OpenCV visual engine on screenshot pixels (no model weights, no API call).
                logger.info("Running local OpenCV visual analysis on screenshot pixels...")
                active_model_name = "OpenCV Visual Engine (local_fast)"
                ocv_findings = ocv_analyze_screenshot(screenshot, elements=elements)
                for of in ocv_findings:
                    exp_details = build_explanation_details(
                        of.get("pattern_category", "misdirection"),
                        of.get("title", "Visual Finding"),
                        of.get("evidence", [{}])[0].get("value", "") if of.get("evidence") else "",
                        f"Visual: {of.get('description', '')}",
                        of.get("suggested_action", "Verify visual context before taking action."),
                    )
                    findings.append({
                        "finding_id": f"vis_opencv_{uuid.uuid4().hex[:10]}",
                        "pattern_category": of.get("pattern_category", "misdirection"),
                        "pattern_subtype": of.get("pattern_subtype", "visual_opencv"),
                        "title": of.get("title", "Visual Finding"),
                        "description": of.get("description", ""),
                        "evidence": of.get("evidence", []),
                        "element_selector": of.get("element_selector"),
                        "confidence": round(float(of.get("confidence", 0.7)), 3),
                        "severity": of.get("severity", "medium"),
                        "detector": "OpenCV Visual Engine",
                        "stage": "stage_3_visual",
                        "model_provenance": "OpenCV Visual Engine (local_fast)",
                        "suggested_action": of.get("suggested_action", "Verify visual disclosures before proceeding."),
                    "explanation_details": exp_details,
                    "needs_review": False,
                    "status": "detected"
                })

            elif chosen_engine in ("yolo11n", "local_yolo"):
                # Optional YOLO11n ONNX visual object detector (graceful fallback to OpenCV).
                active_model_name = "YOLO11n ONNX Visual Detector (local)"
                yolo_findings = analyze_screenshot_yolo(screenshot)
                for yf in yolo_findings:
                    exp_details = build_explanation_details(
                        yf.get("pattern_category", "misdirection"),
                        yf.get("title", "Visual Finding"),
                        yf.get("evidence", [{}])[0].get("value", "") if yf.get("evidence") else "",
                        f"Visual: {yf.get('description', '')}",
                        yf.get("suggested_action", "Inspect the flagged visual element."),
                    )
                    bbox = yf.get("bbox")
                    findings.append({
                        "finding_id": f"vis_yolo_{uuid.uuid4().hex[:10]}",
                        "pattern_category": yf.get("pattern_category", "misdirection"),
                        "pattern_subtype": yf.get("pattern_subtype", "visual_yolo"),
                        "title": yf.get("title", "Visual Finding"),
                        "description": yf.get("description", ""),
                        "evidence": yf.get("evidence", []),
                        "element_selector": None,
                        "bbox": bbox,
                        "confidence": round(float(yf.get("confidence", 0.7)), 3),
                        "severity": yf.get("severity", "medium"),
                        "detector": "YOLO11n ONNX",
                        "stage": "stage_3_visual",
                        "model_provenance": "YOLO11n ONNX Visual Detector (local)",
                        "suggested_action": yf.get("suggested_action", "Inspect the flagged visual element."),
                        "explanation_details": exp_details,
                        "needs_review": False,
                        "status": "detected"
                    })

            elif chosen_engine == "local_vlm":
                # Optional Local VLM adapter (LFM2.5-VL-450M / SmolVLM2-256M / Qwen optional).
                active_model_name = "Local VLM Adapter (LFM2.5-VL-450M / SmolVLM2-256M)"
                vlm_res = analyze_with_local_vlm(screenshot, combined_text, elements)
                if vlm_res:
                    for vf in vlm_res.get("findings", []):
                        exp_details = build_explanation_details(
                            vf.get("pattern_category", "misdirection"),
                            vf.get("title", "Visual Finding"),
                            vf.get("evidence_text", ""),
                            f"Visual: {vf.get('evidence_text', '')}",
                            "Review visual context before taking action.",
                        )
                        findings.append({
                            "finding_id": f"vis_vlm_{uuid.uuid4().hex[:10]}",
                            "pattern_category": vf.get("pattern_category", "misdirection"),
                            "pattern_subtype": vf.get("pattern_subtype", "visual_vlm"),
                            "title": vf.get("title", "Visual Finding"),
                            "description": vf.get("evidence_text", ""),
                            "evidence": [
                                {"type": "visual_evidence", "value": vf.get("evidence_text", ""), "source": vf.get("detector", "Local VLM")}
                            ],
                            "element_selector": None,
                            "bbox": vf.get("bbox"),
                            "confidence": round(float(vf.get("confidence", 0.7)), 3),
                            "severity": vf.get("severity", "medium"),
                            "detector": "Local VLM",
                            "stage": "stage_3_visual",
                            "engine_used": vlm_res.get("model", "Local VLM"),
                            "fallback_used": False,
                            "model_provenance": f"{vlm_res.get('model', 'Local VLM')} ({vlm_res.get('provider', 'local_vlm')})",
                            "suggested_action": "Review the flagged visual element manually.",
                            "explanation_details": exp_details,
                            "needs_review": False,
                            "status": "detected"
                        })
        else:
            # Fallback visual heuristics (contrast camouflage, strikethrough styling)
            for el in elements:
                has_strike = bool(el.get("has_strikethrough")) or el.get("tag_name") in ["s", "del", "strike"]
                cr = float(el.get("contrast_ratio", 21.0))
                op = float(el.get("opacity", 1.0))
                sel = el.get("selector", "")
                text = str(el.get("text", "")).strip()

                if has_strike and any(c in text for c in ["₹", "$", "€", "£", "%", "save", "off"]):
                    exp_details = build_explanation_details(
                        "price_comparison_prevention", "Strikethrough Reference Pricing",
                        text, "Visual strikethrough styling detected with discount framing",
                        "Verify authentic retail price before assuming savings."
                    )
                    findings.append({
                        "finding_id": f"vis_heuristic_{uuid.uuid4().hex[:10]}",
                        "pattern_category": "price_comparison_prevention",
                        "pattern_subtype": "strikethrough_pricing",
                        "title": "Visual Strikethrough Reference Pricing",
                        "description": "Crossed-out anchor price is juxtaposed with discounted price to create inflated perception of value.",
                        "evidence": [
                            {"type": "visual_styling", "value": f"strikethrough=true, text='{text[:60]}'", "source": "Visual Layout Engine"}
                        ],
                        "element_selector": sel,
                        "confidence": 0.85,
                        "severity": "medium",
                        "detector": "Visual Layout & Styling Engine",
                        "stage": "stage_3_visual",
                        "model_provenance": "Visual Layout & Contrast Engine",
                        "suggested_action": "Compare baseline rates across competing vendors.",
                        "explanation_details": exp_details,
                        "needs_review": False,
                        "status": "detected"
                    })
                elif cr < 2.5 and op > 0.5 and len(text) > 2 and any(k in text.lower() for k in ["cancel", "no thanks", "decline", "skip", "opt out"]):
                    exp_details = build_explanation_details(
                        "misdirection", "Camouflaged Low-Contrast Decline Option",
                        text, f"Contrast ratio is only {cr}:1 (fails WCAG AA standard)",
                        "Look closely for grayed-out or camouflaged opt-out links."
                    )
                    findings.append({
                        "finding_id": f"vis_contrast_{uuid.uuid4().hex[:10]}",
                        "pattern_category": "misdirection",
                        "pattern_subtype": "contrast_camouflage",
                        "title": "Camouflaged Low-Contrast Decline Option",
                        "description": "The decline option is styled with extremely low visual contrast to discourage users from seeing it.",
                        "evidence": [
                            {"type": "visual_contrast", "value": f"contrast_ratio={cr}:1 (WCAG failure)", "source": "Visual Layout Engine"}
                        ],
                        "element_selector": sel,
                        "confidence": 0.88,
                        "severity": "high",
                        "detector": "Visual Layout & Styling Engine",
                        "stage": "stage_3_visual",
                        "model_provenance": "Visual Layout & Contrast Engine",
                        "suggested_action": "Verify all low-contrast links before confirming default options.",
                        "explanation_details": exp_details,
                        "needs_review": False,
                        "status": "detected"
                    })

        latency = round((time.perf_counter() - t0) * 1000, 2)
        return findings, latency, active_model_name

    def fuse_evidence(self, elements: List[Dict[str, Any]], mode: str = "balanced") -> List[Dict[str, Any]]:
        """
        Unified multi-stage fusion across:
        1. Stage 1: Textual NLP Analysis
        2. Stage 2: UI Element & Structural Analysis (incl. Ads)
        3. Stage 3: Visual Layout & Hierarchy Analysis
        """
        s1_findings, _ = self.run_stage_1_textual_nlp(elements, mode=mode)
        s2_findings, _, _, _ = self.run_stage_2_ui_structural(elements, mode=mode)
        s3_findings, _, _ = self.run_stage_3_visual({}, elements=elements, mode=mode)

        # Merge findings by element_selector
        fused = []
        seen_selectors = {}

        for item in s1_findings + s2_findings + s3_findings:
            sel = item.get("element_selector")
            if sel and sel in seen_selectors:
                existing = seen_selectors[sel]
                # Merge evidence
                for ev in item.get("evidence", []):
                    if not any(e.get("value") == ev.get("value") for e in existing.get("evidence", [])):
                        existing["evidence"].append(ev)
                # Boost confidence with Noisy-OR
                c1 = existing["confidence"]
                c2 = item["confidence"]
                boosted = 1.0 - ((1.0 - c1) * (1.0 - c2 * 0.7))
                existing["confidence"] = round(min(0.99, max(c1, boosted)), 3)
                existing["detector"] = f"{existing.get('detector', '')} + {item.get('detector', '')}"
            else:
                fused.append(item)
                if sel:
                    seen_selectors[sel] = item

        return fused

    def calculate_page_risk(self, findings: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Calculate page-level risk score from 0 to 100 based on findings, severities, and unique pattern categories.
        - 0-25: Low estimated risk (Green)
        - 26-65: Moderate estimated risk (Yellow)
        - 66-100: High estimated risk (Red)
        """
        if not findings:
            return {
                "risk_score": 0.0,
                "risk_level": "low",
                "indicator_color": "green",
                "explanation": "No deceptive patterns detected on this page."
            }
            
        score = 0.0
        unique_categories = set()
        
        # Deduplicate by category + normalized evidence text to avoid duplicate DOM matches
        seen = set()
        deduped = []
        for f in findings:
            key = (f.get("pattern_category"), (f.get("evidence", [{}])[0].get("value","") if f.get("evidence") else "").lower().strip()[:80])
            if key in seen:
                continue
            seen.add(key)
            deduped.append(f)
        findings = deduped
        
        for f in findings:
            sev = f.get("severity", "medium").lower()
            conf = float(f.get("confidence", 0.7))
            weight = SEVERITY_WEIGHTS.get(sev, 25.0)
            score += weight * conf
            unique_categories.add(f.get("pattern_category"))
            
        diversity_multiplier = 1.0 + (len(unique_categories) - 1) * 0.10
        raw = score * diversity_multiplier
        total_score = 100.0 * (1.0 - __import__("math").exp(-raw / 90.0))
        total_score = round(min(100.0, total_score), 1)
        
        if total_score <= 25.0:
            level = "low"
            color = "green"
            explanation = "Low overall risk. Minor or isolated notices detected."
        elif total_score <= 65.0:
            level = "medium"
            color = "yellow"
            explanation = "Moderate estimated risk. Multiple deceptive or manipulative cues detected."
        else:
            level = "high"
            color = "red"
            explanation = "High estimated risk. Severe or coercive patterns detected on this page."
            
        return {
            "risk_score": total_score,
            "risk_level": level,
            "indicator_color": color,
            "explanation": explanation
        }

    def analyze_page(self, page_data: Dict[str, Any], mode: str = "balanced", vision_model: Optional[str] = "local_fast", cloud_opt_in: bool = False) -> Dict[str, Any]:
        """Execute full transparent 3-stage detection pipeline"""
        elements = page_data.get("elements", [])
        text_blocks = page_data.get("text_blocks", [])
        website_origin = page_data.get("origin", "unknown")
        page_title = page_data.get("title", "")
        screenshot = page_data.get("screenshot")

        # Run Stage 1 (Text NLP)
        s1_findings, s1_ms = self.run_stage_1_textual_nlp(elements, text_blocks=text_blocks, mode=mode)

        # Run Stage 2 (UI Structural & Ads)
        s2_findings, s2_ms, ad_count, s2_stage_latencies = self.run_stage_2_ui_structural(elements, mode=mode)

        # Extract pre-flagged candidate signals from Stages 1 and 2 to cooperatively inform Stage 3
        pre_flagged_signals = []
        for f in s1_findings + s2_findings:
            pre_flagged_signals.append({
                "category": f.get("pattern_category", "unknown"),
                "selector": f.get("element_selector"),
                "title": f.get("title", ""),
                "severity": f.get("severity", "medium"),
                "text": (
                    f.get("explanation_details", {}).get("what_detected", "")
                    or (f.get("evidence", [{}])[0].get("value", "") if f.get("evidence") else "")
                )[:120]
            })

        # Run Stage 3 (Visual Analysis using chosen model)
        s3_findings, s3_ms, s3_model_name = self.run_stage_3_visual(
            page_data, screenshot=screenshot, elements=elements, mode=mode,
            vision_model=vision_model, pre_flagged_signals=pre_flagged_signals,
            cloud_opt_in=cloud_opt_in
        )

        # Fuse evidence across all 3 stages without hiding individual stage outputs
        fused_findings = []
        seen_selectors = {}
        for item in s1_findings + s2_findings + s3_findings:
            sel = item.get("element_selector")
            if sel and sel in seen_selectors:
                existing = seen_selectors[sel]
                for ev in item.get("evidence", []):
                    if not any(e.get("value") == ev.get("value") for e in existing.get("evidence", [])):
                        existing["evidence"].append(ev)
                c1 = existing["confidence"]
                c2 = item["confidence"]
                boosted = 1.0 - ((1.0 - c1) * (1.0 - c2 * 0.7))
                existing["confidence"] = round(min(0.99, max(c1, boosted)), 3)
                existing["detector"] = f"{existing.get('detector', '')} + {item.get('detector', '')}"
            else:
                fused_findings.append(item)
                if sel:
                    seen_selectors[sel] = item

        # Collapse repeated identical findings (e.g. 15 sponsored cards) into one grouped finding
        grouped = {}
        for f in fused_findings:
            key = (f.get("pattern_category"), f.get("title"))
            if key not in grouped:
                f = dict(f)
                f["occurrences"] = 1
                grouped[key] = f
            else:
                grouped[key]["occurrences"] = grouped[key].get("occurrences", 1) + 1
                # Merge evidence if new
                for ev in f.get("evidence", []):
                    if not any(e.get("value") == ev.get("value") for e in grouped[key].get("evidence", [])):
                        grouped[key].setdefault("evidence", []).append(ev)
        fused_findings = list(grouped.values())

        risk_eval = self.calculate_page_risk(fused_findings)

        # Assemble structured MultiStageResults
        stages = {
            "stage_1_text": {
                "stage_name": "stage_1_text",
                "stage_title": "Stage 1: Textual NLP Analysis",
                "status": "completed",
                "model_name": "sentence-transformers/all-MiniLM-L6-v2 Semantic Classifier" if self.hf_embedder else "Word+Char TF-IDF Ensemble",
                "findings_count": len(s1_findings),
                "findings": s1_findings,
                "latency_ms": s1_ms,
                "extra_metrics": {"candidate_texts_scanned": len(elements) + len(text_blocks)}
            },
            "stage_2_ui": {
                "stage_name": "stage_2_ui",
                "stage_title": "Stage 2: UI & Structural Analysis",
                "status": "completed",
                "model_name": "Enhanced Cost-Sensitive HistGradientBoosting UI Classifier + Ad Engine",
                "findings_count": len(s2_findings),
                "findings": s2_findings,
                "latency_ms": s2_ms,
                "ad_ms": s2_stage_latencies.get("ad_ms"),
                "rules_ms": s2_stage_latencies.get("rules_ms"),
                "ui_ms": s2_stage_latencies.get("ui_ms"),
                "extra_metrics": {"ads_detected": ad_count, "ui_elements_scanned": len(elements)}
            },
            "stage_3_visual": {
                "stage_name": "stage_3_visual",
                "stage_title": "Stage 3: Visual Analysis",
                "status": "completed",
                "model_name": s3_model_name,
                "findings_count": len(s3_findings),
                "findings": s3_findings,
                "latency_ms": s3_ms,
                "extra_metrics": {"screenshot_provided": bool(screenshot)}
            }
        }

        # Synthesize Executive Deceptive Strategy Summary
        count = len(fused_findings)
        if count == 0:
            exec_summary = f"Clean & Transparent: No known deceptive interface patterns were identified across the scanned page of {website_origin}. The layout complies with ethical consumer standards."
        else:
            categories = list(set(f.get("pattern_category", "dark_pattern").replace("_", " ") for f in fused_findings))
            cat_str = ", ".join(categories[:4])
            if risk_eval["risk_level"] == "high" or risk_eval["risk_score"] > 65:
                posture = "High Behavioral Manipulation"
                advice = "Exercise extreme caution: check for pre-selected optional fees, disguised partner ad widgets, and countdown timers before confirming commitments or making payments."
            elif risk_eval["risk_level"] == "medium" or risk_eval["risk_score"] > 25:
                posture = "Moderate Deceptive Tactics"
                advice = "Review itemized billing terms and confirm choices independently of high-pressure prompts or emotional decline copy."
            else:
                posture = "Low-Risk / Minor Deceptive Cues"
                advice = "Standard caution recommended; verify consent toggles and external sponsor links."
            exec_summary = f"{posture}: {count} deceptive pattern(s) identified across {website_origin} involving {cat_str}. {advice}"

        multimodal_report = {
            "slm_model": s3_model_name,
            "visual_findings_count": len(s3_findings),
            "stages_executed": 3,
            "fusion_strategy": "tri-stage_hybrid",
            "inference_time_ms": round(s3_ms, 2)
        }

        summary = build_summarizer_summary(fused_findings, risk_eval["risk_score"], risk_eval["risk_level"])

        return {
            "scan_id": f"scan_{uuid.uuid4().hex[:12]}",
            "website_origin": website_origin,
            "page_title": page_title,
            "operating_mode": mode,
            "risk_score": risk_eval["risk_score"],
            "risk_level": risk_eval["risk_level"],
            "indicator_color": risk_eval["indicator_color"],
            "findings_count": len(fused_findings),
            "findings": fused_findings,
            "stages": stages,
            "executive_summary": exec_summary,
            "model_version": _VERSION,
            "explanation": risk_eval["explanation"],
            "multimodal_report": multimodal_report,
            "multimodal_analysis_available": True,
            "summary": summary,
        }

    def analyze_multimodal_page(
        self,
        page_data: Dict[str, Any],
        screenshot: Optional[Any] = None,
        mode: str = "balanced",
        vision_model: Optional[str] = "local_fast",
        cloud_opt_in: bool = False
    ) -> Dict[str, Any]:
        """Comprehensive Multimodal scan engaging all 3 stages with screenshot"""
        page_data["screenshot"] = screenshot
        return self.analyze_page(page_data, mode=mode, vision_model=vision_model, cloud_opt_in=cloud_opt_in)

# Global singleton
inference_engine = EthicalEyeInferenceEngine()
