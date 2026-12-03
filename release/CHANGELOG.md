# Ethical Eye Release Change Log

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
