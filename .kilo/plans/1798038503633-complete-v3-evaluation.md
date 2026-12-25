# Plan: Complete Remaining v3 Evaluation & Verification

## Goal
Finish all remaining items from `agent_20_site_full_local_test.md` so the 20-site live evaluation is fully verified and committed on `feat/v3-multimodal-upgrade`.

## Constraints
- Stay on branch `feat/v3-multimodal-upgrade`; never touch `main`.
- Keep `cloud_opt_in: false` (LOCAL ONLY); zero cloud API keys.
- Report backend scan results only (not client fallback).
- Do not merge to `main`.

## Remaining Items (from agent_20_site_full_local_test.md)

### Item A — 20 LIVE HTTP 200 Table
Blocked sites: Goibibo, IRCTC, Udemy, Coursera, Unacademy, Policybazaar, Groww, CRED, MakeMyTrip.
Replace each blocked site with its backup listed in Phase 2 of the instruction doc so the table reaches 20 LIVE `HTTP 200` rows.
- Task A1: Update `scripts/run_20_site_live_sweep.py` site list to use backups for blocked domains.
- Task A2: Record every blocked attempt in a separate table (do not mask as LIVE).
- Task A3: Confirm HTTP status is captured; never classify 403/503/CAPTCHA as LIVE.
- Task A4: Re-run sweep until 20 LIVE rows achieved.

### Item B — Per-Component Timings & Firing Counts (Phase 3.1–3.2)
- Task B1: Add separated timings: `page_load_ms`, `dom_extract_ms`, `screenshot_capture_ms`, `backend_rules_ms`, `backend_text_ms`, `backend_ui_ms`, `backend_opencv_ms`, `backend_yolo_ms`, `backend_total_ms`.
- Task B2: Add per-component firing counts: `rules_findings` (+ rule_ids), `text_ml_findings`, `ui_gbdt_findings`, `opencv_signals`, `yolo_detections` (or `FALLBACK_NO_WEIGHTS`), `fusion_final_findings`.
- Task B3: Do NOT mix page-load time with backend scan latency.

### Item C — Human-Auditable Finding Samples (Phase 3.3)
- Task C1: For every site with findings, save top 5 findings verbatim: category, severity, confidence, evidence_text, selector, contributing_modalities[].
- Task C2: Store top findings in each site JSON and in the V2 report.

### Item D — Local Qwen 0.5B Proof (Phase 3.4)
- Task D1: Run `qwen_local_05b` locally on at least 5 real flagged findings across 5 websites.
- Task D2: Measure model load time (ms), generation latency (ms), peak RAM (MB).
- Task D3: Capture exact generated explanation text.
- Task D4: Re-run finding through `agent_chain.py`; assert SQLite `explanation_cache` HIT (0 ms LLM call, 0 tokens).

### Item E — Interactive Extension UX Proof (Phase 3.5)
- Task E1: Verify `#ethical-eye-overlay-host` count == 1 and shadowRoot highlight count >= 1 on flagged pages.
- Task E2: Verify `popup.html` renders: Risk Score, Rule-Based Summary, LOCAL ONLY badge, category counts.
- Task E3: Verify Click-to-Focus & Pulse scrolls the page.
- Task E4: Verify clicking `False Positive` returns HTTP 200 and increments SQLite `feedback` table row count (print BEFORE and AFTER counts).
- Task E5: Verify back-to-back double screenshot capture (< 200 ms apart) completes cleanly with 0 rate-limit errors.
- Task E6: Verify navigating from flagged site -> Wikipedia/MDN clears stale highlights.
- Task E7: Verify 0 outbound cloud AI requests during the entire run.

### Item F — Ground-Truth Precision/Recall/F1 (Phase 3.6)
- Task F1: Suite A (offline held-out dataset): report N, Acc, P, R, F1, ROC-AUC, Brier, ECE for Text ML, UI GBDT, Hybrid Fusion.
- Task F2: Suite B (4 controlled local HTML ground-truth pages): report TP, FP, TN, FN, Acc, P, R, F1 per component (Rules-only, Text-only, UI-only, OpenCV, Full Hybrid).
- Task F3: Suite C (20 live sites): manual precision audit of top 30 sampled findings; mark each TRUE_POSITIVE / FALSE_POSITIVE / UNCERTAIN with exact evidence_text.

### Item G — Screenshots (Phase 4.4)
- Task G1: Generate JPEG q=70, max 1024 px screenshots showing visible highlights on Amazon, Flipkart, Booking.com, Hostinger, SourceForge, The Guardian, plus Wikipedia/MDN clean controls and popup.html.
- Task G2: Save under `documentation/v3/final_eval/screenshots/`.

### Item H — Final Verification & Commit (Phase 4.5)
- Task H1: `pytest -v tests/` (0 unexpected failures; only optional missing-weight tests skipped).
- Task H2: `node --check extension/*.js` pass.
- Task H3: `git status` clean; commit everything on `feat/v3-multimodal-upgrade`; do not merge to main.

## Affected Files
- `scripts/run_20_site_live_sweep.py` — sweep runner (site list, timings, per-component counts)
- `backend/detection/rules.py` — rule engine
- `backend/detection/ad_detector.py` — ad detection
- `ml/inference.py` — fusion/dedup/risk curve
- `extension/content.js` — extraction/overlay host
- `backend/main.py` — scan endpoint
- `agent_chain.py` — summarizer/cache proof
- `documentation/v3/final_eval/` — V2 report, detailed CSV, ablation CSV, screenshots

## Validation
- Sweep yields 20 LIVE HTTP 200 rows (blocked listed separately).
- Per-component counts and timings present for every site.
- Top-5 findings per site stored verbatim.
- Qwen 0.5B inference log + cache-hit proof captured.
- SQLite feedback BEFORE/AFTER counts printed.
- Manual precision audit of 30 findings (TP/FP/UNCERTAIN).
- Suite A/B/C metrics reported.
- Screenshots present under `documentation/v3/final_eval/screenshots/`.
- `pytest -v tests/` passes; `node --check extension/*.js` passes.
- Commit on `feat/v3-multimodal-upgrade`.

## Open Questions (resolve before execution)
- Confirm the 9 blocked sites' backups from Phase 2 are acceptable replacements.
- Confirm `agent_chain.py` path and SQLite schema for cache-hit verification.
- Confirm whether Suite B local HTML fixtures already exist or must be created.
