# Ethical Eye Release Change Log

## v3.0.0 - Production Release (2026-12-24)

### New Features
- **33 structural detection rules** (DP_RULE_001–DP_RULE_033) including forced action, price comparison prevention, intermediate currency, and privacy manipulation rules.
- **OpenCV visual engine**: standalone computer vision detection (cookie banners, popups, deceptive buttons) — no Qwen weights required.
- **Zero-token local summarizer**: audit summaries generated without LLM token consumption.
- **Multi-provider API key manager** with `LOCAL ONLY` / `CLOUD OPT-IN` popup badge (Local-Only, Gemini Flash, Groq, NVIDIA NIM, OpenRouter).
- `rule_id` and `summary` fields in scan responses; `ensureOverlayHost()` in content script.

### Architecture Changes
- Single-source version `3.0.0` across backend, extension manifest, and health endpoint.
- `is_text` fix (+20.6% recall, +8.4% F1); `agent_chain` arity/cache fix.
- `requirements-vision.txt` and `requirements-vlm.txt` split for slimmer installs.

### Fixes
- Duplicate `const observer` removed from content script.
- Repo cleanup: removed `.kilo/`, `tasks/`, root `reports/`, scratch scripts and sweep logs; deduplicated `.gitignore`.

### Verified Metrics (93-site 3-Tier Evaluation)
- **80 LIVE / 12 HTML_FIXTURE / 0 ERROR**
- Exact Tier Accuracy 46.2%; ±1 Tolerance 80.6%; Binary Accuracy 68.8%
- Precision 78.3%; Recall 74.6%; F1 76.4%; FPR 43.3%
- 20-site live sweep: 20 LIVE, 0 blocked, all HTTP 200

## v2.0.0 - Production Release (2026-10-13)

### New Features
- Leak-Free Verified Metrics: Phase 4 artificially inflated metrics audited and replaced with genuine, leak-free evaluations on expanded multi-website human-verified corpus
- Genuine Multimodal AI: Incorporates visual patch projection and reasoning via Qwen/Qwen3.5-0.8B paired with fast structural DOM heuristics and calibrated text/UI classifiers
- Browser Ready (MV3): Fully functional in Google Chrome and Microsoft Edge with on-page bounding-box highlights, interactive evidence tooltips, popup controls, and offline local audit dashboard
- 100% On-Device & Privacy-Preserving: Strictly binds to 127.0.0.1. Redacts passwords and sensitive card data before analysis. Never transmits page data to external cloud services

### Architecture Changes
- Restructured project directories: reports/ to documentation/ for cleaner organization
- Updated .gitignore with comprehensive exclusion patterns for GitHub release
- Phase 5 final verified release reports consolidated under documentation/phase5/

### Fixes
- Artificial metric inflation from Phase 4 resolved with independent verification
- Multi-signal evidence fusion layer calibrated to prevent double-counting of correlated signals
- Privacy redaction pipeline enhanced for payment fields and credit card numbers

### Release Package
- Production release packaged under release/ for standalone university demonstration
- Includes sanitized extension bundle, installation scripts, and technical documentation
- 56 automated tests with 100% pass rate verified
