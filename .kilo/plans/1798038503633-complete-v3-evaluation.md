# Plan: Complete Ethical Eye v3 evaluation and verification

## Goal
Finish remaining v3 deliverables: tune extraction/rules, generate V2 report/CSVs, run E2E, collect proofs, final tests, commit.

## Constraints
- Stay on feat/v3-multimodal-upgrade; never touch main.
- Keep cloud_opt_in false (local only).
- Do not merge to main.
- Report backend scan results only (not client fallback).

## Affected Boundaries
- extension/content.js extraction and overlay host
- backend/detection/rules.py and calculate_page_risk
- ml/inference.py fusion/dedup
- scripts/run_20_site_live_sweep.py
- documentation/v3 final artifacts

## Data Flow
- Playwright extracts DOM via content.js GET_DOM_ELEMENTS
- Python posts payload to /api/v1/scan
- Backend returns findings, stages, risk_score
- Sweep stores JSON and generates CSV/report

## Failure Modes
- Backend unreachable -> scan fails; must surface error, not fallback
- 0 findings -> extraction/rules tuning needed
- Overlay host not mounted -> retry on load + timeout

## Tasks
1. Tune content.js extraction and rules.py so live sites produce grounded findings.
2. Regenerate LIVE_20_WEBSITE_REPORT_V2.md, live_20_sites_detailed.csv, component_ablation_v3.csv.
3. Run Playwright E2E on local fixtures and 6+ real sites; capture host/shadow/highlight counts.
4. Collect Qwen 0.5B inference logs, agent_chain cache-hit proof, UX/feedback proof.
5. Run pytest and node checks; commit on feat/v3-multimodal-upgrade.

## Validation
- pytest tests/ passes
- node --check extension/*.js passes
- report includes per-component counts and top findings
- git status clean after commit


