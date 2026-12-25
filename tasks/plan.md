# Implementation Plan: 3-Tier Exhaustive Evaluation

## Overview
Build and execute `scripts/run_3_tier_eval.py` and `scripts/analyze_3_tier_eval.py` to evaluate Ethical Eye v3.0 across 3 severity levels (High/Moderate/Okay), 18 classes, ~90-108 target sites. Produce presentation-ready confusion matrices, calibration plots, CSVs, and Markdown reports under `documentation/v3/tier_eval/`. Commit cleanly on `feat/v3-multimodal-upgrade` (never `main`).

## Architecture Decisions
- **Backend patch required**: Add `rule_id` field to `FindingResponse` schema and pass `summary` + `rule_id` in both `/scan` and `/scan_multimodal` routes. Needed so the analyzer can report exact `rule_id` for false positives and `rule_based_summary`.
- **Runner** uses `/api/v1/scan_multimodal` with compressed JPEG screenshot (quality 65, max_width 960) + `cloud_opt_in: false` + `vision_model: "local_fast"` — guarantees local-only inference.
- **Site matrix**: 3 levels × 6 classes × 5-6 sites (~90-108 cases) exactly per `agent_3_tier_exhaustive_eval.md`.
- **Checkpoint persistence**: Append to `results_raw.jsonl` after every site for resume support.
- **Dataset fallback**: Blocked sites fall back to HTML fixtures under `documentation/v3/final_eval/ground_truth/`, tagged `DATASET_REF`.
- **Output**: JSONL + CSVs + PNG charts + screenshots + Markdown report.

## Task List

### Wave 1: Foundation (backend patches + plan)
- [ ] Task 1: Create `tasks/plan.md` and `tasks/todo.md`
- [ ] Task 2: Patch `backend/schemas/schemas.py` — add `rule_id: Optional[str] = None` to `FindingResponse`
- [ ] Task 3: Patch `backend/main.py` — pass `rule_id` in findings_resp and `summary=result.get("summary")` in both routes

### Checkpoint: Foundation
- [ ] Backend imports cleanly (`python -c "import backend.main"`)
- [ ] `FindingResponse` has `rule_id` field
- [ ] ScanResponse includes `summary`

### Wave 2: Runner skeleton + complete
- [ ] Task 4: Write `scripts/run_3_tier_eval.py` skeleton (site matrix, Playwright setup, DOM extraction JS)
- [ ] Task 5: Complete per-site loop with checkpoint persistence, dataset fallback, all metrics

### Checkpoint: Runner
- [ ] `scripts/run_3_tier_eval.py` runs end-to-end without errors (dry-run on 1-2 sites)
- [ ] `results_raw.jsonl` written with all required fields

### Wave 3: Analyzer skeleton + complete
- [ ] Task 6: Write `scripts/analyze_3_tier_eval.py` skeleton (load results_raw.jsonl)
- [ ] Task 7: Complete confusion matrix, binary metrics, per-class breakdown, error analysis, calibration

### Checkpoint: Analyzer
- [ ] `scripts/analyze_3_tier_eval.py` computes all metrics from `results_raw.jsonl`
- [ ] 3×3 confusion matrix correct, binary metrics LIVE-only and LIVE+DATASET_REF separate

### Wave 4: Deliverables
- [ ] Task 8: Generate CSV outputs (`all_sites_actual_vs_product.csv`, `class_summary_metrics.csv`, `component_contribution_by_level.csv`)
- [ ] Task 9: Generate charts (PNG) and representative screenshots
- [ ] Task 10: Generate `THREE_TIER_EVALUATION_REPORT.md`

### Wave 5: Verification + commit
- [ ] Task 11: Run `pytest -v tests/` and `node --check extension/*.js`, verify repo size < 500 MB
- [ ] Task 12: Commit cleanly on `feat/v3-multimodal-upgrade`

## Risks and Mitigations
| Risk | Impact | Mitigation |
|------|--------|------------|
| Backend not running during eval | High | Health check at start; fail fast with clear error |
| Sites blocked by CAPTCHA/403 | Medium | Dataset fallback to HTML fixtures, tagged DATASET_REF |
| `rule_id`/`summary` missing from API response | Medium | Patch backend before runner; runner can fall back to direct engine call |
| Repo size > 500 MB | Medium | Screenshots quality=65, max_width=960; only representative captures |
| Qwen weights not downloaded | Low | OpenCV fallback; stage-3 uses DOM heuristics |

## Open Questions
- None — spec is fully specified in `agent_3_tier_exhaustive_eval.md`.

## Parallelization
- Wave 1 tasks 2-3 (schemas.py, main.py) are independent → same wave.
- Wave 4 tasks 8-9 (CSVs, charts/screenshots) touch different output files → could be parallel after analyzer.
- All other tasks are sequential due to dependency chain.
