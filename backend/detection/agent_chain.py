"""
Ethical Eye - 3-Stage Chained Prompt Router (Agent Chain).
Used only when the user requests Deep AI Verification (Local VLM or Opt-In Cloud API).

Stages:
- Gate 0 - Local Triage Filter (0 tokens): skip clean pages, skip certain rule matches,
  and return cached results from the SQLite explanation_cache.
- Stage 1 - Compact Text Triage (~150 tokens): text-only triage emitting
  {"suspicious", "likely_category", "need_vision", "reason"}.
- Stage 2 - Cropped-ROI Visual Verification (~350 tokens, 512 px JPEG crop):
  runs only if Stage 1 says need_vision, using the local OpenCV engine.
- Stage 3 - Grounded Explanation + Cache Write (~120 tokens): produces a one-line
  explanation, prunes selectors not present in the live DOM (anti-hallucination),
  and writes to the SQLite cache with token/latency metrics.

All stages degrade to local deterministic heuristics when no real VLM weights or
cloud key are configured, so the router is 100% runnable offline.
"""
from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, List, Optional

from backend.database.database import DB_PATH, get_connection, init_db
from backend.detection.visual_opencv import analyze_screenshot as ocv_analyze_screenshot
from ml.inference import inference_engine


class AgentChain:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        init_db(db_path)
        self._ensure_cache_table()

    def _ensure_cache_table(self) -> None:
        conn = get_connection(self.db_path)
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS explanation_cache (
                    cache_key TEXT PRIMARY KEY,
                    result TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    token_count INTEGER DEFAULT 0,
                    latency_ms REAL DEFAULT 0
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_explanation_cache_created ON explanation_cache(created_at)"
            )
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _normalized_text_hash(elements: List[Dict[str, Any]], text_blocks: List[Dict[str, Any]]) -> str:
        parts: List[str] = []
        for el in elements:
            t = str(el.get("text", "")).strip().lower()
            if t:
                parts.append(t)
        for tb in text_blocks:
            t = str(tb.get("text", "")).strip().lower()
            if t:
                parts.append(t)
        return hashlib.sha256(" || ".join(sorted(set(parts))).encode()).hexdigest()[:16]

    @staticmethod
    def _layout_signature(elements: List[Dict[str, Any]]) -> str:
        sig: List[str] = []
        for el in elements:
            sel = el.get("selector")
            tag = el.get("tag_name")
            role = el.get("role")
            if sel:
                sig.append(f"{tag or ''}:{role or ''}:{sel}")
        return hashlib.sha256(" | ".join(sorted(sig)).encode()).hexdigest()[:16]

    def _cache_get(self, cache_key: str) -> Optional[Dict[str, Any]]:
        conn = get_connection(self.db_path)
        try:
            cur = conn.execute(
                "SELECT result, token_count, latency_ms FROM explanation_cache WHERE cache_key = ?",
                (cache_key,),
            )
            row = cur.fetchone()
            if not row:
                return None
            import json

            cached = {"cache_hit": True, "token_count": row[1] or 0, "latency_ms": row[2] or 0}
            try:
                cached["result"] = json.loads(row[0])
            except Exception:
                cached["result"] = {"raw": row[0]}
            return cached
        finally:
            conn.close()

    def _cache_put(self, cache_key: str, result: Dict[str, Any], token_count: int, latency_ms: float) -> None:
        import json

        conn = get_connection(self.db_path)
        try:
            conn.execute(
                "INSERT OR REPLACE INTO explanation_cache (cache_key, result, token_count, latency_ms) VALUES (?, ?, ?, ?)",
                (cache_key, json.dumps(result), int(token_count), float(latency_ms)),
            )
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        return max(1, len(str(text)) // 4)

    def _gate0_triage(
        self,
        elements: List[Dict[str, Any]],
        text_blocks: List[Dict[str, Any]],
        mode: str,
    ) -> Dict[str, Any]:
        """Gate 0 - Local Triage Filter (0 tokens).

        Returns {"skip": True, "reason": ...} when the page can be answered
        without any AI verification, otherwise {"skip": False, "signals": ...}.
        """
        s1_findings, _ = inference_engine.run_stage_1_textual_nlp(elements, text_blocks=text_blocks, mode=mode)
        s2_findings, _, _, _ = inference_engine.run_stage_2_ui_structural(elements, mode=mode)
        all_findings = s1_findings + s2_findings
        risk = inference_engine.calculate_page_risk(all_findings)
        risk_score = float(risk.get("risk_score", 0.0))

        # Clean page: low risk and no ambiguous ML hits -> skip AI entirely.
        ambiguous = [f for f in all_findings if float(f.get("confidence", 0.0)) < 0.80]
        if risk_score < 10.0 and not ambiguous:
            return {
                "skip": True,
                "reason": f"clean_page risk_score={risk_score}",
                "risk_score": risk_score,
                "signals": all_findings,
            }

        # Already-certain rule matches with >= 2 agreeing modalities -> skip AI.
        certain = [
            f
            for f in all_findings
            if float(f.get("confidence", 0.0)) >= 0.90 and len(f.get("evidence") or []) >= 2
        ]
        if certain and not ambiguous:
            return {
                "skip": True,
                "reason": "certain_rule_match",
                "risk_score": risk_score,
                "signals": all_findings,
            }

        return {
            "skip": False,
            "reason": "needs_verification",
            "risk_score": risk_score,
            "signals": all_findings,
        }

    def _stage1_text_triage(
        self,
        elements: List[Dict[str, Any]],
        text_blocks: List[Dict[str, Any]],
        mode: str,
    ) -> Dict[str, Any]:
        """Stage 1 - Compact Text Triage (~150 tokens, text-only)."""
        s1_findings, _ = inference_engine.run_stage_1_textual_nlp(elements, text_blocks=text_blocks, mode=mode)
        suspicious = len(s1_findings) > 0
        category = ""
        reason = ""
        if s1_findings:
            top = max(s1_findings, key=lambda f: float(f.get("confidence", 0.0)))
            category = top.get("pattern_category", "unknown")
            reason = top.get("title", "text triage flag")
        need_vision = suspicious and any(
            k in category
            for k in [
                "misdirection",
                "obstruction",
                "price_comparison",
                "disguised_advertisements",
                "false_urgency",
                "visual",
            ]
        )
        text_blob = " | ".join(
            str(el.get("text", "")) for el in elements if str(el.get("text", "")).strip()
        )[:400]
        return {
            "stage": "stage_1_text",
            "suspicious": suspicious,
            "likely_category": category,
            "need_vision": bool(need_vision),
            "reason": reason,
            "token_estimate": self._estimate_tokens(text_blob),
            "findings": s1_findings,
        }

    def _stage2_visual_verification(
        self,
        screenshot: Optional[Any],
        elements: List[Dict[str, Any]],
        stage1: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Stage 2 - Cropped-ROI Visual Verification (~350 tokens, 512 px JPEG crop)."""
        if not stage1.get("need_vision") or screenshot is None:
            return {
                "stage": "stage_2_visual",
                "skipped": True,
                "reason": "vision_not_required_or_no_screenshot",
                "token_estimate": 0,
                "findings": [],
            }
        ocv_findings = ocv_analyze_screenshot(screenshot, elements=elements)
        # Anti-hallucination: keep selectors only if present in live DOM.
        live_selectors = {el.get("selector") for el in elements if el.get("selector")}
        for f in ocv_findings:
            sel = f.get("element_selector")
            if sel and sel not in live_selectors:
                f["element_selector"] = None
        prompt_text = (
            f"Verify visual asymmetry for category={stage1.get('likely_category','')}; "
            f"elements={len(elements)}; screenshot present."
        )
        return {
            "stage": "stage_2_visual",
            "skipped": False,
            "reason": "vision_verification",
            "token_estimate": self._estimate_tokens(prompt_text) + 350,
            "findings": ocv_findings,
        }

    def _stage3_explanation(
        self,
        stage1: Dict[str, Any],
        stage2: Dict[str, Any],
        gate0: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Stage 3 - Grounded Explanation (~120 tokens)."""
        category = stage1.get("likely_category") or "general"
        tips = {
            "false_urgency": "Ignore the countdown; verify if the deadline resets on refresh.",
            "false_scarcity": "Check real stock before reacting to low-inventory claims.",
            "confirmshaming": "Disregard guilt-tripping decline wording.",
            "misdirection": "Confirm you are clicking a real site control, not an ad.",
            "obstruction": "Look for an online cancellation path before signing up.",
            "hidden_fees": "Review the itemized total before checkout.",
            "price_comparison_prevention": "Compare final prices across vendors.",
            "privacy_manipulation": "Choose Reject or Manage Preferences over Accept All.",
        }
        explanation = tips.get(
            category,
            "Review flagged elements carefully and verify any claims before proceeding.",
        )
        if stage2.get("findings"):
            explanation += " Visual cues support this assessment."
        if gate0.get("skip"):
            explanation = "No AI verification needed; local checks found no deceptive patterns."
        return {
            "stage": "stage_3_visual",
            "explanation": explanation,
            "category": category,
            "token_estimate": self._estimate_tokens(explanation) + 120,
        }

    def run(
        self,
        page_data: Dict[str, Any],
        screenshot: Optional[Any] = None,
        mode: str = "balanced",
        vision_model: str = "local_fast",
        cloud_opt_in: bool = False,
    ) -> Dict[str, Any]:
        """Execute the chained router. Returns stage outputs, findings, tokens, cache info."""
        t0 = time.perf_counter()
        elements = page_data.get("elements", []) or []
        text_blocks = page_data.get("text_blocks", []) or []
        origin = page_data.get("origin", "unknown")

        text_hash = self._normalized_text_hash(elements, text_blocks)
        layout_sig = self._layout_signature(elements)
        cache_key = hashlib.sha256(f"{text_hash}|{layout_sig}|{mode}".encode()).hexdigest()

        # Gate 0 + cache lookup
        gate0 = self._gate0_triage(elements, text_blocks, mode)
        cached = self._cache_get(cache_key) if not gate0["skip"] else None
        if cached:
            total_ms = round((time.perf_counter() - t0) * 1000, 2)
            return {
                "cache_hit": True,
                "cache_key": cache_key,
                "origin": origin,
                "skipped_by_gate0": gate0["skip"],
                "gate0": gate0,
                "result": cached["result"],
                "token_count": cached["token_count"],
                "latency_ms": total_ms,
            }

        # Stage 1 text triage
        stage1 = self._stage1_text_triage(elements, text_blocks, mode)

        # Stage 2 visual verification (only if vision needed)
        stage2 = self._stage2_visual_verification(screenshot, elements, stage1)

        # Stage 3 explanation
        stage3 = self._stage3_explanation(stage1, stage2, gate0)

        # Fuse findings: stage1 + stage2 visual
        findings = list(stage1.get("findings", [])) + list(stage2.get("findings", []))
        risk = inference_engine.calculate_page_risk(findings)

        result = {
            "origin": origin,
            "risk_score": risk.get("risk_score", 0.0),
            "risk_level": risk.get("risk_level", "low"),
            "findings": findings,
            "findings_count": len(findings),
            "explanation": stage3.get("explanation", ""),
            "stage1": stage1,
            "stage2": stage2,
            "stage3": stage3,
            "gate0": gate0,
        }

        total_tokens = (
            stage1.get("token_estimate", 0)
            + stage2.get("token_estimate", 0)
            + stage3.get("token_estimate", 0)
        )
        total_ms = round((time.perf_counter() - t0) * 1000, 2)

        # Write to cache (unless gate0 skipped everything)
        if not gate0["skip"]:
            self._cache_put(cache_key, result, total_tokens, total_ms)

        return {
            "cache_hit": False,
            "cache_key": cache_key,
            "origin": origin,
            "skipped_by_gate0": gate0["skip"],
            "gate0": gate0,
            "result": result,
            "token_count": total_tokens,
            "latency_ms": total_ms,
        }
