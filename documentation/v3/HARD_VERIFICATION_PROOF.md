# HARD_VERIFICATION_PROOF.md

## Root Cause of Missing Overlay Host
`#ethical-eye-overlay-host` was never created by `extension/content.js`. Added `ensureOverlayHost()` and call it during initialization; renderHighlights now appends `data-ee-highlight` markers into its Shadow DOM.

## Fix Commit
- `fix(v3): ensure Shadow DOM overlay host mounts and renders highlights reliably` (commit pending with this file)

## Fixture Test Result
Command: `python live_browser_test.py`
Output:
```
host_count: 1
shadow_count: 5
console_errors: ['Failed to load resource: the server responded with a status of 404 (File not found)']
```
Screenshot: `documentation/v3/live_verification/screenshots/fixture_shopping_highlighted.jpg`

## Backend API Results
- GET /api/v1/health: 200, version 3.0.0, models_ready true
- POST /api/v1/scan: 200, 5 findings, risk 100.0, latency 111.75 ms
- POST /api/v1/scan_multimodal: 200, 3 findings, OpenCV Visual Engine (local_fast), 123.75 ms
- GET /api/v1/history: 200
- GET /api/v1/stats: 200
- GET /api/v1/config/providers: 200, local_only_mode true

## Tests
- `pytest -v tests/`: 81 passed, 4 skipped
- `node --check extension/*.js`: pass

## Size
- Repo excluding `.git`, `.venv`, `models`: 34,998,907 bytes
- Extension: 412,782 bytes
- Models: 1,991,719,852 bytes

## Honest Model Status
- OpenCV: ACTIVE (real)
- YOLO11n: NOT DOWNLOADED (fallback)
- LFM2.5-VL / SmolVLM2: NOT DOWNLOADED (fallback)
- Qwen3-VL-0.8B: NOT DOWNLOADED (4 tests skipped)
- all-MiniLM-L6-v2 ONNX: NOT PRESENT (TF-IDF fallback)
EOF