# Ethical Eye v3 Progress Handoff

Branch: feat/v3-multimodal-upgrade
Baseline tag: v2.0-baseline
Last commit: 7926e02 (phases 5-9); V3_PROGRESS.md itself is uncommitted.

## Completed Phases
- Phase 0: baseline tag, branch, venv, dependency install, repo size, node syntax checks, rules tests.
- Phase 1: version single-source (`backend/version.py` = 3.0.0), `is_deceptive` benchmark key fix, `cloud_opt_in` privacy default, `requirements-{core,vision,vlm}.txt` split, `package.json` slimmed, shared `backend/detection/ui_features.py` (18 features).
- Phase 2: `extension/content.js` gains Shadow DOM traversal, same-origin iframes, modal/overlay capture, sibling CTA pairing, incremental idle-time scanning, stable selectors, scrubbed text/context fields.
- Phase 3: 21 rules (DP_RULE_001-012 + 013-022) plus `RULES_REGISTRY`; `backend/detection/visual_opencv.py` added.
- Phase 4: `backend/detection/summarizer.py` (zero-token deterministic) and `backend/detection/agent_chain.py` (3-stage router + SQLite explanation cache).
- Phase 5: background/service-worker and highlighting stabilization implemented in `extension/background.js`/`content.js`.
- Phase 6: `ml/evaluate_v3.py` generates `documentation/v3/{per_website_metrics,component_ablation,prompt_optimization,v2_vs_v3_comparison}.md/.csv`.
- Phase 7: CI workflow `.github/workflows/ci.yml`, `ml/collect_site_samples.py`, `datasets/evaluation/v3_site_registry.json`, 24 site samples across 6 categories, and new unit tests for agent chain/summarizer.
- Phase 8/9: evaluation harness, sample collector, CI, and docs artifacts.

## Current Verification (2026-12-24)
- `.venv` exists; `opencv-python-headless` installed via `requirements-vision.txt`.
- `torch` is NOT installed in `.venv` (needed by three multimodal/Qwen tests).
- Non-torch suite: `52 passed, 5 failed` when excluding `test_multimodal_vision.py`, `test_nvidia_vision.py`, `test_qwen_regression.py`.
  - The 5 failures are expected: `test_api.py::test_health_endpoint`, `test_inference.py::test_inference_engine_models_loaded`, `test_predict_text_deceptive`, and two `test_multimodal.py` tests require downloaded/trained models (none present).
- Full suite currently has collection errors only because `torch`, `cv2` (fixed), and other optional deps are missing.
- `node --check extension/content.js` and `extension/background.js` pass.

## Next for Tomorrow
1. Install/load `torch` + `transformers` in `.venv` or install `requirements-vlm.txt`, then run full suite and the 12 known weight-related failures.
2. Train/download models (`ml/train_text_baseline.py`, `ml/train_ui_model.py`, `ml/download_qwen_local.py`) or use cloud opt-in keys.
3. Validate Phase 4-9 files individually; review `ml/evaluate_v3.py` outputs in `documentation/v3/`.
4. Update `README.md`/`CHANGELOG.md` to v3.0.0 and sync rule count from `RULES_REGISTRY`.
5. Decide merge/PR; keep `main` untouched.
