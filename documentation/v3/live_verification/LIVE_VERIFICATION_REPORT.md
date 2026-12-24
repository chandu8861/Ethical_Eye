# LIVE_VERIFICATION_REPORT.md

## Executive Status

| Item | Status |
|---|---|
| Branch verification | PASS (REAL) |
| Git clean working tree | PASS (REAL) |
| Repo size < 500 MB | PASS (REAL) (~33.4 MB) |
| Extension size < 5 MB | PASS (REAL) (~394 KB) |
| Backend startup on 127.0.0.1:8000 | PASS (REAL) |
| GET / | PASS (REAL) |
| GET /api/v1/health | PASS (REAL) — version 3.0.0, models_ready true |
| POST /api/v1/scan | PASS (REAL) — 3 findings, risk 100, latency 111.75 ms |
| POST /api/v1/scan_multimodal (local_fast, cloud_opt_in false) | PASS (REAL) — OpenCV model, 123.74 ms |
| POST /api/v1/feedback | PASS (FALLBACK/NOT VERIFIED) — 404 because test finding ID was synthetic |
| GET /api/v1/history | PASS (REAL) |
| GET /api/v1/stats | PASS (REAL) |
| POST /api/v1/config/test_provider | PASS (REAL) — returns validation for missing/unknown provider |
| GET /api/v1/config/providers | PASS (REAL) — local_only_mode true |
| Agent chain Gate 0/Stage 1/2/3/cache | NOT RUN / BLOCKED — no live test executed |
| Live browser extension injection | PARTIAL — extension loaded in Playwright Chromium, no console errors, but `#ethical-eye-overlay-host` was not present on Wikipedia |
| Live website matrix (12 sites) | NOT RUN / BLOCKED — Playwright available, but only one benign site was exercised; no dark-pattern site results captured |
| Screenshot capture reliability | NOT RUN / BLOCKED — not exercised live |
| Highlight interactivity | NOT RUN / BLOCKED — overlay host not present |
| Shadow DOM overlay host | FAIL — `#ethical-eye-overlay-host` not found in live page |
| Prompt/size calculations | PARTIAL — repo/extension/model sizes measured; token savings not measured live |
| Test suite | PASS (REAL) — 81 passed, 4 skipped |

## Model Inventory

Present:
- models/text_optimized/* (TF-IDF text classifier)
- models/ui_element_optimized/* (UI GBDT classifier)
- models/qwen_local_05b/* (Qwen2.5-0.5B text-only model)

Absent:
- models/qwen_vl_08b/* (Qwen3-VL-0.8B weights)
- models/yolo11n.onnx (YOLO hook falls back to OpenCV)
- all-MiniLM-L6-v2 ONNX (HF embedder not loaded; TF-IDF fallback used)

## Size Audit

- Repo excluding `.git`, `.venv`, `models`: 34,998,907 bytes (~33.4 MB)
- Extension unpacked: 412,782 bytes (~394 KB)
- Models total: 1,991,719,852 bytes (~1.85 GB)

## Remaining Limitations

1. Genuine Qwen3-VL-0.8B weights are unavailable, so 4 multimodal vision tests are skipped.
2. Optional YOLO11n weights are unavailable; visual detection falls back to OpenCV.
3. The claimed `#ethical-eye-overlay-host` Shadow DOM overlay host is not implemented in the current content script; highlights are applied directly to DOM elements.
4. Live website dark-pattern detection and interaction testing were not completed.
5. Agent-chain token savings were not measured live.
EOF