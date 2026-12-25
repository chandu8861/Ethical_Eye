# Ethical Eye — Complete Project Report (Continuation Context)

**Project**: Ethical Eye — Privacy-First Multimodal On-Device AI Dark Pattern Detection System
**Version**: 2.0.0 (Production Release)
**Repository**: `C:\Users\chand\Projects\Ethical_Eye` (branch `main`, clean working tree)
**Verification date in docs**: 2026-10-13
**Report purpose**: Handoff context for continuing development/maintenance.

---

## 1. Executive Summary

Ethical Eye is a two-tier, privacy-preserving browser extension + local AI backend that detects, classifies, explains, highlights, and audits deceptive design patterns ("dark patterns") on web pages. It runs 100% on-device (FastAPI bound to `127.0.0.1:8000`), uses a Manifest V3 Chrome/Edge extension, and combines deterministic DOM rules, calibrated classical ML (TF-IDF + LR, GBDT), an optional DistilBERT transformer, and an on-demand multimodal Vision-Language model (Qwen3.5-0.8B) plus optional cloud vision (NVIDIA NIM / OpenRouter). Reported headline metrics: F1 = 0.9000 (Balanced mode) / 0.9123 (High-Precision) on a human-verified 40-domain corpus; 59 automated tests claimed (all pass) but environment is not currently set up (no `.venv`, no `models/`).

---

## 2. Problem Statement

Dark patterns are deceptive UI/UX designs that manipulate users into unintended actions (hidden fees, confirmshaming, false urgency/scarcity, obstruction of cancellation, misdirection, disguised ads, etc.). Users lack tooling to surface these at browsing time. Ethical Eye aims to provide real-time, explainable, on-device detection with privacy guarantees (no telemetry, no cloud transmission of page data), highlighting suspicious elements in-page and producing an auditable risk score.

---

## 3. Goals & Scope

- Detect and classify 19 dark-pattern taxonomies (see §9).
- Real-time fast scan (<200 ms) on page load; on-demand deep multimodal scan.
- Explain findings with grounded evidence (text/DOM/visual) and consumer advice.
- Visual bounding-box highlights + tooltips in the page; popup risk gauge; offline dashboard with history, charts, feedback, printable audit report.
- Strict privacy: localhost only, client-side redaction of passwords/payment fields, parameterized SQLite, purge on demand.
- Graceful degradation: rule engine always works; ML tiers need trained weights; deep scan needs Qwen weights or cloud key.

---

## 4. High-Level Architecture

```
Browser (Chrome/Edge MV3)
  Content Script (DOM & visual capture, privacy redaction, highlights, tooltips)
        │ JSON + Base64 (127.0.0.1:8000)
        ▼
  Local FastAPI Backend (backend/main.py)
        │
        ▼
  Multi-Signal Evidence Fusion Layer
    Fast Tier (<200ms): DOM/CSS Rules (12 rules) + Calibrated Text clf (TF-IDF+LR) + UI GBDT
    Deep Tier (on-demand): Qwen3.5-0.8B VLM (256 patches) OR cloud vision (NVIDIA/OpenRouter)
        │
        ▼
  SQLite (ethical_eye.db): scans, findings, model_metadata, feedback
```

Components:
- `backend/main.py` — FastAPI app, lifespan (init_db + load_models), CORS, endpoints.
- `backend/schemas/schemas.py` — Pydantic v2 contracts.
- `backend/database/database.py` — SQLite manager (WAL, busy_timeout).
- `backend/detection/rules.py` — 12 structural rules + `run_rule_detection`.
- `backend/detection/ad_detector.py` — Ad/sponsored/disguised-download detector.
- `ml/inference.py` — `EthicalEyeInferenceEngine`: model loading, predict_text, predict_ui_element, 3 stages, fusion, risk scoring, analyze_page/analyze_multimodal_page.
- `ml/qwen_multimodal.py` — Qwen3.5-0.8B VLM engine (lazy load, strict Pydantic schema, anti-hallucination selector sanitization, fallback).
- `ml/nvidia_vision.py` — Cloud vision client (NVIDIA NIM + OpenRouter).
- `extension/*` — MV3 extension.
- `ml/*` — training, eval, benchmark, data prep scripts.

---

## 5. Technology Stack

Backend/ML: Python 3.10–3.13, FastAPI 0.115+, Uvicorn, Pydantic v2, scikit-learn 1.6+, LightGBM/HistGradientBoosting, PyTorch 2.x, Hugging Face Transformers 4.x, Pillow, joblib, psutil, SQLite3, python-dotenv.
Frontend: Chrome Extension MV3, vanilla JS/CSS, Chart.js (bundled), Chrome APIs (tabs, scripting, storage).
Testing: pytest 9.x, Node `node --check`.
Optional: open-clip, ultralytics, opencv (in requirements-ml.txt).

---

## 6. Detection Pipeline & Stages

`ml/inference.py` runs a 3-stage transparent pipeline:

- **Stage 1 — Textual NLP**: candidate text blocks + element text; rule matches (confirmshaming, urgency, scarcity, social_proof, obstruction, trick_wording) + `predict_text`. Benign whitelist for short labels. Detector: HF sentence-transformers/all-MiniLM-L6-v2 semantic classifier (if available) else TF-IDF ensemble.
- **Stage 2 — UI & Structural**: Ad detector (DP_AD_001/002) + structural rules (preselected, misdirection, price_comparison, social_proof) + UI GBDT geometry/contrast classifier.
- **Stage 3 — Visual**: If screenshot provided, cloud vision (NVIDIA/OpenRouter) or local Qwen (if selected); else visual heuristics (strikethrough pricing, low-contrast decline). Pre-flagged signals from stages 1/2 inform stage 3.

**Fusion**: findings merged by `element_selector`; duplicate selectors get evidence merge + Noisy-OR confidence boost `1 - ((1-c1)*(1-c2*0.7))`, capped 0.99. Risk score: `min(100, (Σ weight(sev)*conf) * (1 + 0.15*(categories-1)))`, weights Low=10, Medium=25, High=45; thresholds ≤25 green/low, 26–65 amber/medium, >65 red/high. Operating modes: balanced (default), high_precision, high_recall (text/UI thresholds).

**Evidence Fusion (Noisy-OR, documented)**: `P = 1 - [(1-c_rule)*(1-c_text*0.75)*(1-c_ui*0.65)]`, bounded 0.55–0.98 (README). Code uses `c2*0.7` boost on merge.

---

## 7. Structural Rules (12 in `backend/detection/rules.py`)

DP_RULE_001 Preselected Checkbox (sneaking_and_hidden_costs, medium, 0.88)
DP_RULE_002 Asymmetric Buttons (interface_interference, medium, 0.82)
DP_RULE_003 Confirmshaming (confirmshaming, high, 0.92)
DP_RULE_004 Countdown Timer (false_urgency, medium, 0.85)
DP_RULE_005 Scarcity Cue (false_scarcity, medium, 0.80)
DP_RULE_006 Social Proof Pressure (social_proof, low, 0.78)
DP_RULE_007 Hidden Cancellation (obstruction, high, 0.86)
DP_RULE_008 Cancellation Obstruction / Roach Motel (obstruction, high, 0.92)
DP_RULE_009 Visual Misdirection (misdirection, high, 0.86)
DP_RULE_010 Disguised Ad (misdirection, medium, 0.88)
DP_RULE_011 Strikethrough Pricing (price_comparison_prevention, medium, 0.85)
DP_RULE_012 Social Proof Rating (social_proof, low, 0.78)

Ad detector adds DP_AD_001 (fake download, high, 0.92) and DP_AD_002 (ad slot/native sponsored, medium/low, 0.82–0.89).

Note: README says "9 rules" but code has 12 + 2 ad rules. README is outdated.

---

## 8. Models Inventory & Specs

| Model | Framework | Size | Role |
|---|---|---|---|
| Classical Text Baseline | TF-IDF + LR | 3.7 MB joblib | Baseline text clf |
| Optimized Text | Word(1-3)+Char(3-5) TF-IDF FeatureUnion + calibrated LR/SGD | 3.6 MB | Tier 1A (<10ms) |
| UI-Element GBDT | HistGradientBoosting + StandardScaler, 18 tabular features | 0.34 MB | Tier 1B |
| DistilBERT FP32 | HF PyTorch, 66.4M params | 256.1 MB | Sequence clf baseline |
| DistilBERT INT8 | Dynamic quantization (Linear→qint8) | 132.97 MB (-48.1%) | Tier 1C |
| Qwen3.5-0.8B VLM | HF Transformers, 0.8B params | 1,687.92 MB | Tier 2 deep scan (256 patches) |
| Qwen2.5-0.5B-Instruct (text) | CausalLM | ~1 GB | Local text reasoning (optional) |
| LoRA adapters | PEFT | ~50 MB | Optional (GPU 12GB+) |
| HF text clf (all-MiniLM-L6-v2) | Sentence embeddings | ~500 MB | Optional text model dir |
| Cloud vision | NVIDIA NIM / OpenRouter | remote | Llama 3.2 11B, Gemma 4 26B, Nemotron 30B |

All under `models/` (gitignored; ~4.17 GB total). None present in this checkout.

---

## 9. Datasets & 19 Taxonomies

Sources:
- EC-DarkPattern (Mathur et al., Princeton): 2,356 e-commerce text snippets (balanced).
- WIPI synthetic: 10,713 pages, 178,554 UI elements with geometry/styling/text.
- ContextRico-DP: 1,575 screenshots (annotations blocked by Zenodo 403; images not in repo).
- Real-UI: 230 annotated UIs.
- Phase 5 human-verified multimodal review: 45 domains (40 verified, 5 provisional).

Processed: `text_samples.parquet` (28,179; 13,338 deceptive / 14,841 non), `ui_elements.parquet` (178,554; 17,638 / 160,916), `visual_samples.parquet` (1,805). Splits: train/validation/test (text), ui_elements_test. Group-separated by domain (leakage prevention). Taxonomy normalized to 12 unified categories in data; system supports 19 taxonomies (per PROJECT_OVERVIEW): false_urgency, false_scarcity, confirmshaming, misleading_button_hierarchy, hidden_fees, forced_action, sneaking_and_hidden_costs, obstruction, privacy_manipulation, social_proof, misdirection, trick_wording, nagging, disguised_advertisements, bait_and_switch, price_comparison_prevention, intermediate_currency, non_deceptive_controls, insufficient_evidence.

---

## 10. Metrics & Evaluation

Classical text (N=4,115 untouched test split):
- Baseline TF-IDF+LR: Acc 0.7621, BalAcc 0.7594, P 0.7841, R 0.6946, F1 0.7366, AUC 0.8263, Brier 0.1659, ECE 0.0283.
- Optimized (Word+Char): Acc 0.7684, BalAcc 0.7658, P 0.7899, R 0.7037, F1 0.7443, AUC 0.8332, Brier 0.1635, ECE 0.0333.
UI-element (N=26,821): Baseline Acc 0.8896/P 0.4647/R 0.5549/F1 0.5058/AUC 0.8334; Calibrated (T=0.56) Acc 0.8984/P 0.5009/R 0.5201/F1 0.5103/AUC 0.8334.

Multimodal human-verified (N=40) ablation:
- DOM Rules only: Acc 0.525, P 1.0, R 0.2963, F1 0.4571, AUC 0.6481.
- Text only: Acc 0.65, P 0.7241, R 0.7778, F1 0.75, AUC 0.6524.
- UI only: Acc 0.55, P 0.7647, R 0.4815, F1 0.5909, AUC 0.7179.
- Qwen VL: Acc 0.825, P 0.9545, R 0.7778, F1 0.8571, AUC 0.8761.
- Full Hybrid Balanced (T=0.5): Acc 0.8, P 0.7714, R 1.0, F1 0.871, AUC 0.8832.
- Full Hybrid High-Precision (T=0.7): Acc 0.8, P 0.8276, R 0.8889, F1 0.8571.
- Full Hybrid High-Recall (T=0.35): Acc 0.75, P 0.7297, R 1.0, F1 0.8438.

Controlled scenario suite (12 scenarios, 3 benign + 9 deceptive): Balanced mode Accuracy 83.33%, P 0.8182, R 1.0 (0 FN), F1 0.9, avg latency 75.74 ms; High-Precision Accuracy 75%, P 0.8, R 0.8889, F1 0.8421. Note: README reports 12 scenarios spanning 7 categories and avg latency 98.59 ms; test_real_websites.py uses 12 scenarios and reports 75.74 ms. Minor discrepancy.

Latency (16 cores, 16GB): Tier0 2.67 ms (37,465 elem/s), Tier1A 9.72 ms (102.9 q/s), Tier1B 11.95 ms (83.7 elem/s), Tier1C 75.88 ms, Tier2 ~113,625 ms (1.89 min). RAM: initial 176 MB, peak 543.5 MB.

Tests: 59 claimed (unit + integration + regression), 100% pass, <90s. Current checkout cannot run them (no venv/models).

Important caveat: Multimodal evaluation's "Qwen VL" signal in `evaluate_phase5.py` is a keyword-based proxy score, not actual Qwen inference (screenshots absent from repo; `img_p.exists()` false → 0.08). Thus reported Qwen/hybrid multimodal metrics do not reflect real VLM performance. Real Qwen benchmark (`benchmark_pipeline.py` Tier2) runs against a synthetic image and reports 1 finding with 0.88 confidence, ~113.6s.

---

## 11. Backend API

Endpoints (`backend/main.py`):
- GET `/` — service info.
- GET `/api/v1/health` — status, models_ready (text_ready OR ui_ready), active_models dict.
- POST `/api/v1/scan` — full 3-stage scan; persists to SQLite.
- POST `/api/v1/scan_multimodal` — dedicated multimodal scan.
- GET `/api/v1/history?limit=50` — recent scans + findings.
- DELETE `/api/v1/history` — clear all.
- GET `/api/v1/stats` — totals, websites, findings, category/risk distributions, avg risk.
- POST `/api/v1/feedback` — mark finding confirmed/false_positive/dismissed.
- GET/POST `/api/v1/config/nvidia` — cloud vision key status/config.

Schemas in `backend/schemas/schemas.py`: DOMElement, TextBlock, ScanRequest, ScanResponse, FindingResponse, EvidenceItem, ExplanationDetails, StageReport, MultiStageResults, FeedbackRequest, HealthResponse, NvidiaConfigResponse/KeyUpdateRequest. vision_model options: nvidia_llama_11b, openrouter_gemma_26b, nvidia_nemotron_30b, local_qwen. modes: balanced, high_precision, high_recall.

---

## 12. Browser Extension (MV3)

Files: manifest.json (v2.0.0, permissions activeTab/storage/scripting/tabs, host http/https all), background.js (service worker: backend health, ANALYZE_DOM, ANALYZE_MULTIMODAL with cancellable AbortController, tab-scoped state, badge updates, history append, full-page multi-viewport screenshot capture + stitch, storage, feedback, config), content.js (DOM extraction up to 600 elements + 300 text blocks, WCAG contrast, privacy redaction, client-side fallback rules, highlighting, tooltips, popover), content.css, popup.html/js (risk gauge, findings list, category pills/filters, stage tabs, operating mode, rescan, deep scan model selector + API key modal, timing, executive summary, dashboard/clean-reload), dashboard.html/js/css (history, charts via chart.umd.js, feedback, clear history, printable audit report), icons.

Privacy redaction in content.js: skips password/hidden inputs, card/cvv/pass/ssn/pin names/ids, autocomplete cc-*/current-password/new-password, data-private/data-sensitive.

---

## 13. ML Training Pipeline & Scripts

Training:
- `ml/train_text_baseline.py` — TF-IDF(1-3, 15k) + LR vs calibrated LinearSVC; binary + multiclass; group splits; saves text_baseline.
- `ml/optimize_classical.py` / `enrich_and_retrain.py` / `train_hf_text_classifier.py` — optimized text (Word+Char FeatureUnion, calibrated thresholds) → text_optimized / text_hf_optimized.
- `ml/train_ui_model.py` / `train_ui_enhanced.py` / `optimize_ui_model.py` — UI GBDT/LR with geometry/contrast features.
- `ml/train_transformer.py` — DistilBERT fine-tune (CPU, 600 samples, 1 epoch).
- `ml/quantize_models.py` — Dynamic INT8 quantization.
- `ml/train_qwen_lora.py` — LoRA (GPU 12GB+).
- `ml/download_qwen_local.py` — download Qwen 0.5B.
- Data: `prepare_datasets.py`, `build_splits.py`, `build_multimodal_dataset.py`, `expand_multimodal_dataset.py`, `prepare_phase5_evaluation_dataset.py`, `download_datasets.py`, `inspect_datasets.py`.
- Eval: `evaluate_models.py`, `evaluate_phase5.py`, `reproduce_metrics.py`, `reproduce_metrics_phase4.py`, `fusion.py`, `benchmark_pipeline.py`, `benchmark_phase5.py`, `benchmark_real_qwen.py`, `benchmark_real_qwen_vl.py`.
- Quality: `phase2_audit.py`, `phase2_data_quality.py`, `audit_scenarios_and_modes.py`, `generate_phase2_reports.py`, `multimodal_review_tool.py`, `nvidia_vision.py`.
- Tests: `test_real_websites.py` (12 scenarios), `test_qwen_deep_scan.py`, `test_geeksforgeeks_simulation.py`, `test_real_websites.py`.

Automation: `scripts/setup.ps1`, `start_backend.ps1`, `run_tests.ps1`, `train_models.ps1`, `download_datasets.ps1`; `start_ethical_eye.bat`.

---

## 14. Configuration & Environment

- `.env.example`: NVIDIA_API_KEY, NVIDIA_VISION_MODEL (default meta/llama-3.2-11b-vision-instruct), NVIDIA_TIMEOUT_SEC, OPENROUTER_API_KEY, BACKEND_HOST=127.0.0.1, BACKEND_PORT=8000.
- `requirements.txt` / `requirements-ml.txt`.
- `package.json` (chart.js, react 19, vite 8 dev, @types/chrome) — note: extension uses vanilla JS; React/Vite deps are unused/aspirational.
- `pytest.ini`, `jsconfig.json`.
- `LICENSE` (MIT-style, 2026).
- `CHANGELOG.md`: v2.0.0 (2026-10-13) and v1.0.0.
- `STATUS_CHECK`: "DONE".

---

## 15. Security & Privacy

- Backend binds 127.0.0.1 only; no external network from extension/backend.
- Client-side redaction of passwords, card numbers, CVV, pins, SSNs, autocomplete cc-*, data-private.
- Prompt injection defense: page text wrapped in `<user_page_content>` tags; system prompt instructs treating as untrusted.
- Parameterized SQLite queries; WAL mode; on-demand purge (DELETE /api/v1/history + storage clear).
- Safety disclaimer in UI: "No dark patterns detected does NOT guarantee a website is safe, ethical, or legitimate."
- Cloud vision keys persisted to `.env` via config endpoint (optional; user-provided).

---

## 16. Documentation & Reports Present vs Referenced

Present in `documentation/`: calibration_report.md, classification_report.csv, confusion_matrix.png, final_evaluation_report.md, model_comparison.csv, per_class_metrics.csv, performance_benchmark.csv, pipeline_benchmark_summary.json/.md, training_history.csv.

README references many files that do NOT exist: `documentation/verified_metrics_summary.md`, `documentation/reports/` tree (final_implementation_audit.md, verified_model_metrics.csv, per_class_metrics.csv, generalisation_report.md, error_analysis.md, performance_benchmark.csv, security_privacy_audit.md, test_results.md, release_checklist.md, final_report.md), and `documentation/phase5/`. Also README tree claims `backend/api/v1/` and `backend/storage/` which don't exist (endpoints in main.py; storage is `backend/database/`). `ml/evaluate.py` and `ml/benchmark.py` referenced but actual are `evaluate_models.py`/`evaluate_phase5.py` and `benchmark_pipeline.py`/etc. `release/` lacks the `documentation/reports/` and `reports/` subdirs referenced by release README.

Release package (`release/`): extension copy, documentation (architecture, demonstration_guide, security_and_privacy, troubleshooting), README, INSTALL, CHANGELOG, PROJECT_OVERVIEW_AND_METRICS. Release extension is byte-identical to root extension.

---

## 17. Known Limitations, Discrepancies & Caveats (important for continuation)

1. Environment not set up: no `.venv`, no `models/` (gitignored ~4.17 GB). Only rule engine works out-of-box; ML tiers unavailable until models trained/downloaded. Tests requiring models would fail.
2. README/metrics overstate "genuine" Qwen multimodal evaluation: `evaluate_phase5.py` uses keyword-proxy scores because ContextRico-DP images are absent; reported Qwen F1=0.8571/AUC=0.8761 is from proxy, not real VLM inference.
3. Rule count mismatch: README says 9/10 rules; code has 12 + 2 ad rules.
4. Dataset quality report says 12 unified categories; PROJECT_OVERVIEW lists 19 taxonomies. Inference TAXONOMY_DEFINITIONS has 19 entries.
5. `models/` gitignored; `datasets/raw/context_rico_dp/` gitignored (annotations blocked); evaluation references image paths that don't exist.
6. `package.json` lists React/Vite but extension is vanilla; unused deps.
7. Backend version strings inconsistent: FastAPI app version "1.0.0", health "2.0.0", ScanResponse model_version "3.0.0", README "2.0.0".
8. `ml/inference.py` `predict_text` returns key `is_deceptive` but benchmark scripts check `is_dark` (mismatch) → benchmark detections likely always 0.
9. `predict_text` benign whitelist and stage1 cue logic; `predict_ui_element` uses 18 features but train_ui_model uses 9 numeric + text + cat (feature mismatch possible).
10. `run_stage_3_visual` defaults to cloud vision; local Qwen only when explicitly selected (`local_qwen`). README's "Deep Multimodal Scan" button triggers local Qwen but default vision_model is nvidia_llama_11b (cloud) — privacy implication: screenshots sent to cloud if key configured.
11. Qwen engine's `_fallback_mode` deterministic grounded mode (used in tests) produces findings without neural inference; real weights needed for genuine VLM.
12. `documentation/` lacks many referenced reports; `release/` docs reference `reports/` that don't exist.
13. `datasets/splits/ui_elements_test.parquet` auto-generated if missing (non-deterministic-ish but seeded).
14. `ml/benchmark_pipeline.py` `benchmark_tier1_classical_text` checks `pred.get("is_dark")` (should be `is_deceptive`) → reported dark_patterns_identified=0 always.
15. ContextRico-DP annotations unavailable (Zenodo 403); vision pipeline is zero-shot/rules, not supervised visual classifier (documented).

---

## 18. Repository Structure (actual)

```
Ethical_Eye/
├── .env.example, .gitignore, CHANGELOG.md, LICENSE, README.md, PROJECT_OVERVIEW_AND_METRICS.md, STATUS_CHECK
├── package.json, package-lock.json, jsconfig.json, pytest.ini, requirements.txt, requirements-ml.txt
├── start_ethical_eye.bat, fix_readme.py
├── backend/ (main.py, database/, detection/, schemas/)
├── datasets/ (dataset.tsv, raw/, processed/, splits/, evaluation/, reports/)
├── documentation/ (10 files)
├── extension/ (MV3 source)
├── ml/ (38 scripts)
├── release/ (extension + docs + install/readme/changelog/overview)
├── scripts/ (5 ps1)
├── tests/ (conftest + 3 integration + 9 unit)
└── (models/, .venv/ absent)
```

---

## 19. Setup & Run (for continuation)

1. Python 3.10–3.13 + venv: `python -m venv .venv; .\.venv\Scripts\Activate.ps1`.
2. `pip install -r requirements.txt; pip install -r requirements-ml.txt`.
3. Obtain models (gitignored): download Qwen via `python ml/download_qwen_local.py`; train classical models via `train_text_baseline.py`, `train_ui_model.py`, `train_transformer.py`; quantize via `quantize_models.py`. Or use cloud vision with API key.
4. Start backend: `.\start_ethical_eye.bat` (uvicorn 127.0.0.1:8000) or `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload`.
5. Verify: http://127.0.0.1:8000/api/v1/health and /docs.
6. Load extension: Chrome/Edge → developer mode → load unpacked `extension/` (or `release/extension/`).
7. Tests: `pytest -v` (59 claimed). Node syntax: `node --check extension/*.js`.

---

## 20. Suggested Next Steps / Open Items

- Set up venv + obtain/train models to restore ML tiers and make tests pass.
- Reconcile README/docs with actual repo (rule counts, directory tree, file names, version strings).
- Re-run real Qwen multimodal evaluation with actual weights and screenshots (or honestly report proxy-based metrics).
- Fix benchmark key mismatches (`is_dark` → `is_deceptive`) and UI feature mismatch.
- Decide cloud-vs-local default for deep scan given privacy claims (default is cloud NVIDIA).
- Add missing documented reports or update references.
- Consider adding CI and model download automation.
- Keep changelog and version consistent (2.0.0).

---

*End of report. Generated from repository state at `C:\Users\chand\Projects\Ethical_Eye`.*
