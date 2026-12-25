# Ethical Eye Change Log

## [3.0.0] - 2026-12-24 (feat/v3-multimodal-upgrade)
### Added
- `DP_RULE_015` Nagging Modal Frequency rule (repeat/persistent fixed dialogs reopening after close) in `backend/detection/rules.py`, auto-registered in `ALL_RULES` / `RULES_REGISTRY`.
- `DP_RULE_030`–`DP_RULE_033` rules (forced action, price comparison prevention, intermediate currency, privacy manipulation) bringing the rule engine to **33 rules** (DP_RULE_001–DP_RULE_033).
- `backend/detection/visual_opencv.py`: standalone OpenCV visual engine (edge/contour/color heuristics for cookie banners, popups, deceptive buttons) that fires independently — no Qwen weights required.
- `backend/detection/visual_yolo.py`: optional YOLO11n ONNX visual object detector with graceful fallback when `models/yolo11n.onnx` or onnxruntime is missing.
- `backend/detection/local_vlm.py`: optional local VLM adapter supporting `LFM2.5-VL-450M` (GGUF Q4_0) and `SmolVLM2-256M`; Qwen3-VL-0.8B optional, all backends degrade gracefully offline.
- Zero-token local text summarizer: audit summaries generated without any LLM token consumption.
- Multi-provider API key manager (`backend/detection/api_key_manager.py`) — Local-Only default, Gemini Flash, Groq, NVIDIA NIM, OpenRouter; `.env` persistence; popup badge `LOCAL ONLY` (green) vs `CLOUD OPT-IN` (amber).
- `POST /api/v1/config/test_provider`, `GET /api/v1/config/providers` endpoints; `rule_id` and `summary` fields in scan responses.
- Wired YOLO11n and Local VLM into `ml/inference.py` Stage 3 visual pipeline as optional engines.
- `requirements-vision.txt` and `requirements-vlm.txt` split for slimmer installs.

### Changed
- Single-source version `3.0.0` across `backend/version.py`, `extension/manifest.json`, and `/api/v1/health`.
- `is_text` fix in `ml/inference.py` (+20.6% recall, +8.4% F1 on text tier).
- `backend/detection/agent_chain.py` arity/cache mismatch fix.
- `ensureOverlayHost()` added to extension content script; duplicate `const observer` removed.
- OpenCV detection thresholds lowered; fires independently of other tiers.

### Fixed
- Repo cleanup: removed `.kilo/`, `tasks/`, root `reports/`, scratch scripts and sweep logs from disk and tracking; deduplicated `.gitignore`.
- 93-site 3-tier evaluation: 93/93 records, 0 errors; Exact Tier Accuracy 46.2%, ±1 Tolerance 80.6%, Binary Accuracy 68.8%, Precision 78.3%, Recall 74.6%, F1 76.4%.
- Release bundle `release/extension/` synced from `extension/`.

## [2.0.0] - 2026-10-13

## [2.0.0] - 2026-10-13
### Added
- Phase 5 final verified release with leak-free evaluation metrics
- Genuine multimodal AI with Qwen3.5-0.8B vision-language model
- 100% on-device privacy preservation (127.0.0.1 only)
- FastAPI backend with dual-tier scan routing (Fast Scan vs Deep Scan)
- Manifest V3 browser extension with offline audit dashboard
- Multi-signal evidence fusion layer with calibrated probabilistic Noisy-OR framework

### Changed
- Migrated from reports/ to documentation/ directory structure
- Updated .gitignore with comprehensive exclusion patterns
- Reorganized phase reports under documentation/phase5/

### Fixed
- Artificially inflated Phase 4 metrics audited and replaced with genuine evaluations
- Privacy redaction for passwords and sensitive card data before analysis
- Structural DOM rule engine false positive reductions

## [1.0.0] - Initial Release
- Initial multimodal dark pattern detection system
- Text classifier (TF-IDF + Logistic Regression)
- UI element geometric classifier (GBDT)
- Structural DOM heuristic rule engine (10 rules)
- Basic FastAPI backend endpoints