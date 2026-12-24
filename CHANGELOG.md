# Ethical Eye Change Log

## [3.0.0] - 2026-12-24 (feat/v3-multimodal-upgrade)
### Added
- `DP_RULE_015` Nagging Modal Frequency rule (repeat/persistent fixed dialogs reopening after close) in `backend/detection/rules.py`, auto-registered in `ALL_RULES` / `RULES_REGISTRY` (22 rules total).
- `backend/detection/visual_yolo.py`: optional YOLO11n ONNX visual object detector (popups, cookie banners, fake download buttons, badge overlays, close icons) with graceful fallback when `models/yolo11n.onnx` or onnxruntime is missing.
- `backend/detection/local_vlm.py`: optional local VLM adapter supporting `LFM2.5-VL-450M` (GGUF Q4_0) and `SmolVLM2-256M`, keeping `Qwen3.5-0.8B` optional for backwards compatibility; all backends degrade gracefully offline.
- `backend/detection/api_key_manager.py`: multi-provider API key manager (Local-Only default, Gemini Flash, Groq, NVIDIA NIM, OpenRouter) with `.env` persistence.
- `POST /api/v1/config/test_provider` endpoint to verify provider key connectivity without sending page content; `GET /api/v1/config/providers` lists provider status.
- Popup badge **`LOCAL ONLY`** (green) vs **`CLOUD OPT-IN`** (amber) reflecting cloud key configuration.
- Wired YOLO11n and Local VLM into `ml/inference.py` Stage 3 visual pipeline as optional `yolo11n`/`local_vlm` engines.
- `requirements-vision.txt` and `requirements-vlm.txt` split for slimmer installs.

### Changed
- Single-source version `3.0.0` across `backend/version.py`, `extension/manifest.json`, and `/api/v1/health`.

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