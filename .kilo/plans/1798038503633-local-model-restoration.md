# Plan: Restore Local Model Ingestion & Verify Result Persistence

**Goal:** Make the Ethical Eye local deception-detection models functional end-to-end, and verify that scan results are persisted to the local SQLite database.

**Status:** Draft — implementation-ready once decisions below are confirmed.

---

## Current State (facts, verified)

- `models/` directory does not exist. No model artifacts on disk.
- `ml/inference.py:192` `load_models()` checks `models/text_hf_optimized/`, `models/text_optimized/`, `models/text_baseline/` for text classifier + vectorizer, and `models/ui_element_optimized/` / `models/ui_element/` for UI models. All paths are absent → all models are `None`.
- `ml/qwen_multimodal.py:222` checks `models/qwen_vl_08b/` and `models/qwen_local_05b/` for Qwen weights. Neither exists → Qwen runs in rule-based fallback mode (`is_genuine_multimodal=False`).
- `backend/main.py:92` health endpoint reports `models_ready` as `text_ready or ui_ready` — currently `False`.
- Test results: `test_inference_engine_models_loaded`, `test_predict_text_deceptive`, `test_genuine_qwen_weights_exist`, `test_evidence_fusion_combines_signals` all fail. Confirmed pre-existing on HEAD (stashed changes, re-ran, same failures).
- Result persistence path: `POST /api/v1/scan` → `inference_engine.analyze_page()` → `save_scan()` → `backend/ethical_eye.db` (scans + findings tables).
- Training scripts available: `ml/train_text_baseline.py` (TF-IDF + LR/SVM → `models/text_baseline/`), `ml/train_ui_model.py` (HistGradientBoosting → `models/ui_element/`), `ml/train_hf_text_classifier.py` (HF → `models/text_hf_optimized/`), `ml/train_qwen_lora.py` (Qwen LoRA), `scripts/train_models.ps1` (orchestrator: text baseline + UI model + evaluation).
- Training data: `datasets/splits/train.parquet` exists.

---

## Decisions (recommended)

| Decision | Recommendation | Rationale |
|---|---|---|
| 1. Which models to train first | Classical models: text baseline + UI element | Smallest, fastest path to `models_ready=True`. Training scripts + data already present. HF/Qwen can follow. |
| 2. Qwen3.5-0.8B vision weights | Defer to Phase 4 (stretch) | ~2GB download, CPU inference is slow, and classical models + rule engine already cover text/UI detection. Revisit if multimodal vision is required. |
| 3. Verification method | Unit tests + live API scan + DB query | Unit tests confirm model loading; API scan confirms end-to-end inference; DB query confirms result persistence. |
| 4. Backend restart after training | Required | `inference_engine` is a singleton loaded at import/backend startup. Must restart backend to pick up new `models/` artifacts. |

---

## Ordered Task List

### Phase 1 — Train classical models (text + UI)
1. Execute `scripts/train_models.ps1` (or run `ml/train_text_baseline.py` then `ml/train_ui_model.py` directly) to train and save:
   - `models/text_baseline/vectorizer.joblib` (or `tfidf_vectorizer.joblib`)
   - `models/text_baseline/binary_model.joblib`
   - `models/text_baseline/multiclass_model.joblib`
   - `models/text_baseline/threshold_config.json`
   - `models/ui_element/ui_preprocessor.joblib`
   - `models/ui_element/ui_binary_model.joblib`
   - `models/ui_element/ui_multiclass_model.joblib`
   - `models/ui_element/ui_model_metadata.json`
2. Verify all expected files exist under `models/text_baseline/` and `models/ui_element/`.

### Phase 2 — Reload backend and confirm model readiness
3. Restart the FastAPI backend (`uvicorn backend.main:app --host 127.0.0.1 --port 8000`).
4. Call `GET /api/v1/health` and confirm:
   - `models_ready == true`
   - `active_models.optimized_text_classifier == true`
   - `active_models.optimized_ui_element_classifier == true`

### Phase 3 — Unit test verification
5. Run `pytest tests/unit/test_inference.py -v` and confirm all tests pass:
   - `test_inference_engine_models_loaded` — all three models non-None
   - `test_predict_text_deceptive` — `is_deceptive == 1` for obvious deceptive copy
   - `test_predict_text_benign` — `is_deceptive == 0` for benign copy
   - `test_predict_ui_element` — returns valid result dict
   - `test_evidence_fusion_combines_signals` — returns >= 2 findings
   - `test_calculate_page_risk_empty` / `high` — correct risk levels
   - `test_analyze_page_end_to_end` — stages present, model_version valid

### Phase 4 — End-to-end result persistence verification
6. Send a live `POST /api/v1/scan` request with a deceptive test page (elements with countdown text, confirmshaming link, preselected checkbox).
7. Confirm response contains `risk_score`, `risk_level`, `findings_count >= 1`, and populated `findings[]` with `pattern_category`, `confidence`, `severity`, `detector`, `stage`.
8. Call `GET /api/v1/history` and confirm the scan record appears with associated findings.
9. Call `GET /api/v1/stats` and confirm `total_scans >= 1`, `total_findings >= 1`, category distribution populated.
10. Query `backend/ethical_eye.db` directly (sqlite3) to confirm rows exist in both `scans` and `findings` tables with matching `scan_id`.

### Phase 5 — Qwen multimodal (stretch, optional)
11. Download Qwen3.5-0.8B vision weights to `models/qwen_vl_08b/`.
12. Restart backend, call `GET /api/v1/health`, confirm `qwen_multimodal_slm` still marked true (it's informational; genuine multimodal requires weights).
13. Run a multimodal scan with a screenshot and confirm `multimodal_report.is_genuine_multimodal == true`.

---

## Validation Criteria (all must pass for Phase 1–4)

- [ ] `models/text_baseline/` contains vectorizer + binary + multiclass + threshold_config
- [ ] `models/ui_element/` contains preprocessor + binary + multiclass + metadata
- [ ] `GET /api/v1/health` returns `models_ready: true`
- [ ] `pytest tests/unit/test_inference.py` — 0 failures
- [ ] Live scan returns `findings_count >= 1` for deceptive test page
- [ ] `GET /api/v1/history` returns the scan with findings
- [ ] `GET /api/v1/stats` shows `total_scans >= 1` and `total_findings >= 1`
- [ ] SQLite `scans` and `findings` tables have matching rows

---

## Failure Modes & Rollback

- **Training script fails** (missing dependency, data issue): Check `ml/train_text_baseline.py` and `ml/train_ui_model.py` for sklearn/pandas availability. Fall back to training each script individually to isolate the failure.
- **Models load but inference still returns 0**: Check `ml/inference.py:263` — `predict_text` returns early if `text_binary_clf` is None. Verify `load_models()` actually assigned the objects (add logging if needed).
- **Scan saves but DB query returns empty**: Verify `backend/ethical_eye.db` path matches `database.py:16` `DB_PATH`. Confirm `save_scan()` committed (it calls `conn.commit()`).
- **Backend won't restart**: Port 8000 may still be bound. Kill existing uvicorn process first.

---

## Open Questions (confirm before implementation)

1. **Qwen weights**: Defer Qwen3.5-0.8B vision download to Phase 5 stretch? (Recommended: yes — classical models are sufficient for text/UI detection; Qwen is ~2GB and slow on CPU.)
2. **HF vs baseline**: After classical models work, should we also train `ml/train_hf_text_classifier.py` into `models/text_hf_optimized/`? (Recommended: yes, as a secondary pass since inference.py checks HF dir first.)
3. **Test data for live scan**: Should the verification scan use synthetic DOM elements, or target one of the 20 known deceptive sites from `datasets/evaluation/live_20_sites/`? (Recommended: synthetic elements for speed and determinism; use live sites only if regression testing against real pages is needed.)

---

## Files Touched (by implementation agent)

- `models/` (new directory, created by training scripts)
- `backend/ethical_eye.db` (created/updated by `save_scan`; already gitignored)
- `backend/main.py` — no changes needed (restart only)
- `ml/inference.py` — no changes needed
- Test files — no changes needed
