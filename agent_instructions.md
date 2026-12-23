# AGENT_INSTRUCTIONS.md — Ethical Eye v3.0 Safe Upgrade Guide

> **How to use this file:** Hand this file directly to your coding agent (Cursor, Claude Code, Copilot Workspace, Codex, Windsurf, etc.) from the root of the `Ethical_Eye` repository. It is designed to execute phase-by-phase on an **isolated Git branch** so your working `main` branch is never broken.

---

## 0. Non-Negotiable Safety & Constraint Rules

1. **NEVER modify `main` directly.** All work happens on a dedicated feature branch (`feat/v3-multimodal-upgrade`). Only merge after all Phase 7 verification gates pass AND the user explicitly approves.
2. **Preserve working baseline.** Tag the current working state (`v2.0-baseline`) before changing a single line. If any phase breaks existing tests, fix or revert that commit—do not disable or delete tests to make CI green.
3. **Hard size budget:** Keep the **repository + extension package under 500 MB** (excluding gitignored downloaded weights in `models/`). Keep `models/` and raw screenshots in `.gitignore`.
4. **100% Local-First Privacy Default:** No DOM data, text, or screenshots may ever leave `127.0.0.1` unless the user **explicitly enables cloud opt-in AND provides an API key**. Redact passwords, `cc-*`, CVV, SSN, OTP, and `data-private` fields before any extraction or capture.
5. **Fast On-Device CPU Performance:**
   - Fast Scan (DOM rules + Text ML + UI GBDT): **< 200 ms**
   - Local Visual Scan (OpenCV + optional YOLO11n ONNX): **< 100 ms**
   - Optional Local VLM (e.g., `LFM2.5-VL-450M` Q4_0 / `SmolVLM2-256M`): on-demand only, never blocking page load.
6. **Strict Metric Honesty:** Never report keyword-proxy scores as "genuine VLM" metrics. Label every evaluation output with its exact mode (`proxy`, `rules_only`, `local_opencv`, `local_vlm`, or `cloud_opt_in`).

---

## 1. Phase 0 — Git Isolation & Baseline Verification

Run these exact steps first and log the results in `documentation/v3/baseline_check.md`:

```bash
# 1. Verify clean working tree on main
git status
git branch

# 2. Tag the untouched working project for instant rollback
git tag -a v2.0-baseline -m "Untouched working Ethical Eye v2.0 state"

# 3. Create and switch to the isolated upgrade branch
git checkout -b feat/v3-multimodal-upgrade

# 4. Record current repository size (excluding .git and models/)
# PowerShell:
# Get-ChildItem -Recurse -File | Where-Object { $_.FullName -notmatch '\\\.git\\|\\models\\' } | Measure-Object Length -Sum
# Bash:
# du -sh --exclude=.git --exclude=models .
```

**Baseline Checks (record pass/fail before editing):**
- Run `node --check extension/*.js` (must pass).
- Check Python venv (`.venv`); if missing, create it and install `requirements.txt` (do NOT break system Python).
- Run `pytest -v tests/unit/test_rules.py` to confirm Tier 0 rules pass out of the box.
- **Commit checkpoint:** `git commit --allow-empty -m "chore(v3): create baseline checkpoint on feat/v3-multimodal-upgrade"`

> **Rollback Command (if ever needed):** `git checkout main` leaves the original project 100% untouched.

---

## 2. Phase 1 — Bug Fixes, Hygiene & Dependency Slimming

Fix every verified v2.0 discrepancy before adding new features:

1. **Single-source version (`3.0.0`):**
   - Create `backend/version.py` with `__version__ = "3.0.0"`.
   - Import it in `backend/main.py`, `/api/v1/health`, and `ScanResponse.model_version`.
   - Update `extension/manifest.json` `"version": "3.0.0"`.
2. **Fix benchmark key mismatch:**
   - Standardize on `is_deceptive` everywhere. Update `ml/benchmark_pipeline.py` (and any other script reading `pred.get("is_dark")`) to use `pred.get("is_deceptive")`.
3. **Fix UI feature mismatch (Single Shared Extractor):**
   - Create `backend/detection/ui_features.py` defining a deterministic **18-feature vector**:
     - Geometry: `width`, `height`, `area`, `aspect_ratio`, `viewport_area_ratio`, `is_above_fold`
     - Typography & style: `font_size`, `font_weight_num`, `opacity`, `z_index_norm`, `border_radius`
     - Contrast & asymmetry: `wcag_contrast_ratio`, `sibling_area_ratio`, `sibling_contrast_diff`, `is_primary_button_color`
     - Semantic flags: `is_button_or_link`, `is_checkbox_prechecked`, `has_close_icon_shape`
   - Import this exact function in **both** `ml/train_ui_model.py` and `ml/inference.py`.
4. **Fix cloud privacy default contradiction:**
   - Change `run_stage_3_visual` default from `nvidia_llama_11b` to `local_fast`.
   - Guard all outbound API calls behind an explicit `cloud_opt_in: bool = False` flag in `ScanRequest`.
5. **Slim repository dependencies (< 500 MB rule):**
   - Remove unused `react`, `react-dom`, `vite`, `@types/react` from `package.json` (extension is vanilla JS).
   - Split Python requirements into:
     - `requirements-core.txt`: FastAPI, Uvicorn, Pydantic v2, scikit-learn, joblib, pandas, numpy, pyarrow, pytest, httpx, python-dotenv, pillow.
     - `requirements-vision.txt`: `opencv-python-headless`, `onnxruntime` (lighter than full PyTorch + ultralytics!).
     - `requirements-vlm.txt`: optional heavy deps (`torch`, `transformers`, `llama-cpp-python` or `onnxruntime`) for local VLM users.
6. **Phase 1 Gate:** Run `pytest -v tests/unit/test_rules.py tests/unit/test_database.py` and `node --check extension/*.js`. Commit: `fix(v3): resolve version drift, is_dark mismatch, UI feature parity, and privacy default`.

---

## 3. Phase 2 — Enhanced Data Extraction & Site-Category Dataset Pipeline

### 3.1 Upgrade `extension/content.js` Data Extraction
Enhance DOM extraction while keeping privacy redaction strict and non-blocking:
- **Shadow DOM & Same-Origin Iframe Traversal:** Safely extract visible interactive elements inside open Shadow Roots (`el.shadowRoot`) and same-origin iframes (skip cross-origin iframes gracefully with `try/catch`).
- **Dynamic Modal / Overlay Capture:** Flag elements with `position: fixed/sticky`, high `z-index` (`>= 100`), `role="dialog"`, or `aria-modal="true"`. Record backdrop dim percentage if present.
- **Sibling CTA Pairing:** Group buttons inside the same dialog/form/card so the backend can compute **exact relative asymmetry** (e.g., `"Accept All"` 220×48 bright blue vs. `"Reject"` 60×18 low-contrast gray link).
- **Clean Text + Context Extraction:** Extract visible button text, parent heading/label, `aria-label`, `title`, and nearby price/timer spans—scrubbing any input matching password, `cc-*`, CVV, SSN, OTP, email/phone values, or `data-private`.
- **Incremental Scanning (`requestIdleCallback`):** Process up to 600 elements + 300 text blocks in 12 ms slices so scrolling and clicking on heavy SPAs (Amazon, Flipkart, etc.) never freeze.
- **Stable CSS Selector Generator:** Prefer `data-testid`, unique `#id`, or short structural path; validate every selector against `document.querySelector()` before returning.

### 3.2 Multi-Category Website Dataset (6 Classes, 18–24 Sites)
Create `datasets/evaluation/v3_site_registry.json` covering **6 distinct website classes** (3–4 real websites per class, including **both deceptive-prone and clean/benign controls**):

| Class | Example Target Websites (India + Global) | Key Dark Patterns to Capture & Label |
|---|---|---|
| **1. E-Commerce / Shopping** | `amazon.in`, `flipkart.com`, `myntra.com`, `ajio.com` | False urgency (deal timers), false scarcity (`"Only 1 left"`), strikethrough anchor pricing, sneak-into-basket add-ons/warranties, sponsored disguised products |
| **2. Travel & Booking** | `makemytrip.com`, `booking.com`, `goibibo.com`, `irctc.co.in` | Social proof popups (`"14 people viewing"`), pre-checked travel insurance, hidden convenience/taxes revealed late, confirmshaming decline links |
| **3. Education & EdTech** | `coursera.org`, `udemy.com`, `byjus.com` / `unacademy.com`, `wikipedia.org` *(benign control)* | Artificial enrollment countdowns, auto-renewing trial traps, forced signup gates, nag popups, high-pressure discount banners |
| **4. Finance & Fintech** | `groww.in` / `zerodha.com`, `policybazaar.com`, `cred.club`, `rbi.org.in` *(benign control)* | Hidden fees / fine-print disclosures, pre-checked marketing consent, forced app-download prompts, tricky double-negative checkboxes |
| **5. Utility, SaaS & Downloads** | `adobe.com`, `canva.com`, `softonic.com`, `developer.mozilla.org` *(benign control)* | Roach motel cancellation obstruction, disguised download/ad buttons, asymmetric cookie banners, nagging upgrade modals |
| **6. News & Media** | `ndtv.com`, `timesofindia.indiatimes.com`, `theguardian.com`, `bbc.com` *(control)* | Aggressive ad clutter / disguised ads, notification nagging, privacy/cookie manipulation, paywall obstruction |

**Schema per captured sample (`datasets/evaluation/site_samples/<class>/<site>.json`):**
```json
{
  "site_id": "flipkart_product_01",
  "category": "shopping",
  "url": "https://www.flipkart.com/...",
  "captured_at": "2026-12-23T...",
  "is_benign_control": false,
  "screenshot_relpath": "screenshots/flipkart_product_01.jpg",
  "dom_snapshot": { "elements": [], "text_blocks": [] },
  "ground_truth": [
    {
      "selector": "...",
      "dark_pattern_type": "false_urgency",
      "severity": "medium",
      "evidence_text": "Offer ends in 02:14:09",
      "modalities_expected": ["structural", "text", "visual"]
    }
  ],
  "notes": "Verified manually against rendered screenshot"
}
```

**Data Collection Helper:** Add `ml/collect_site_samples.py` (or export button in popup: **"Export Sanitized Sample JSON"**) so you can browse each target site, click one button to save a privacy-redacted DOM + JPEG snapshot straight into `datasets/evaluation/site_samples/`, manually verify labels, and run repeatable leak-free splits (`GroupKFold` / domain-separated train/val/test so the same site never leaks across splits!).

**Phase 2 Gate:** Confirm at least 18 labeled site captures exist across all 6 classes (with clean benign controls) and zero sensitive fields (passwords/cookies/tokens) remain in saved JSONs. Commit: `feat(v3): upgrade Shadow DOM extraction and 6-class website dataset pipeline`.

---

## 4. Phase 3 — Rules Expansion, Fast Local Vision & Training Improvements

### 4.1 Expanded Rule-Based System (12 -> 24 Rules)
Upgrade `backend/detection/rules.py` into a clean, data-driven `RULES_REGISTRY` (auto-counted for `/api/v1/health` and docs). Keep the existing 12 rules + 2 ad rules, and add 10+ new high-signal rules:
- `DP_RULE_013` **Trick Wording (Double Negative)** — detects `"Uncheck to not receive..."`, `"Do not opt out of..."` (`trick_wording`, high)
- `DP_RULE_014` **Hidden Fees / Late Surcharge** — flags convenience fee, platform fee, handling fee, or GST/taxes revealed only on checkout/payment steps (`hidden_fees`, high)
- `DP_RULE_015` **Nagging Modal Frequency** — detects repeat/persistent fixed dialogs reopening after close (`nagging`, low/medium)
- `DP_RULE_016` **Forced Action / Login Wall** — detects full-screen overlay gating free browsing behind mandatory signup/phone OTP (`forced_action`, medium)
- `DP_RULE_017` **Privacy Manipulation (Cookie Dark Pattern)** — detects `"Accept All"` button brighter/larger than `"Manage Preferences"` / `"Reject All"` inside cookie/consent dialogs (`privacy_manipulation`, high)
- `DP_RULE_018` **Bait-and-Switch CTA** — flags CTA text contradicting surrounding action/href (e.g. `"Free Trial"` linking to annual plan summary) (`bait_and_switch`, high)
- `DP_RULE_019` **Intermediate Currency / Credits** — detects virtual coins/gems/credits hiding real INR/USD prices (`intermediate_currency`, medium)
- `DP_RULE_020` **Auto-Renewal Fine Print** — detects tiny-font (`< 11px`) or low-contrast recurring billing terms near subscribe CTA (`sneaking_and_hidden_costs`, high)
- `DP_RULE_021` **Fake Close / Tiny Dismiss Target** — flags modal close `×` icon `< 16×16 px` or opacity `< 0.5` (`obstruction`, medium)
- `DP_RULE_022` **Pre-Selected Add-on / Insurance Toggle** — covers custom ARIA switches (`role="switch"`, `aria-checked="true"`) in addition to native `<input type="checkbox">` (`sneaking_and_hidden_costs`, high)

### 4.2 Fast Local Visual Analysis (`backend/detection/visual_opencv.py`)
Runs locally on CPU in **< 50 ms** on compressed JPEG screenshots:
- **Rendered-Pixel Contrast Check:** Sample foreground text vs. actual background pixels inside button bounding boxes (catches gradient/image backgrounds that fool DOM CSS checks).
- **Visual Salience Asymmetry (HSV/LAB ΔE):** Measure perceptual color prominence difference between paired accept vs. decline CTAs.
- **Backdrop Dim Ratio:** Measure % of viewport dimmed/blurred behind dialogs (`>35%` signals blocking modal).
- **Urgency Badge Density:** Count high-saturation red/orange pill regions near timers/prices.
- **ROI Cropper:** Crop only flagged regions (+32 px padding, max 512 px edge, JPEG q=0.75) for Stage 3 AI verification—slashing image token usage by 60–85%.

### 4.3 Optional Fast Object Detector (`backend/detection/visual_yolo.py`)
- Optional `YOLO11n` exported to ONNX/INT8 (**~2.8–10.1 MB** on disk).
- Detects visual UI primitives (popups, cookie banners, fake download buttons, badge overlays, close `×` icons).
- Graceful fallback: if `models/yolo11n.onnx` is not present, skip cleanly and rely on OpenCV + DOM.

### 4.4 Improved Training & Fast Local VLM Option
1. **Text Model (`ml/train_text_v3.py`):**
   - Retrain Word(1–3)+Char(3–5) TF-IDF + Calibrated LR/SGD using combined EC-DarkPattern + **site-category domain samples** (strict domain-grouped splits).
   - Optional semantic booster: `all-MiniLM-L6-v2` ONNX (**~80 MB FP32 / ~23 MB INT8**) for paraphrased confirmshaming & trick wording.
2. **UI Geometry Model (`ml/train_ui_v3.py`):**
   - Train LightGBM/HistGradientBoosting using the shared **18-feature `ui_features.py`**, with probability calibration (isotonic/Platt) and threshold tuning per operating mode (`balanced`, `high_precision`, `high_recall`).
3. **Domain-Aware Evidence Fusion (`backend/detection/fusion.py`):**
   - Calibrated Noisy-OR across **all 5 signals**: `rules`, `text`, `ui_gbdt`, `visual_opencv_yolo`, `stage3_ai`.
   - Optimize weights on the validation split (grid search for max F1 subject to target precision) and store them in `config/fusion_weights.json`.
4. **Fast Local VLM Adapter (`backend/detection/local_vlm.py`):**
   - Replace slow `Qwen3.5-0.8B` (1.69 GB, ~113.6 s CPU) as default local VLM with optional:
     - **`LFM2.5-VL-450M` (GGUF Q4_0, ~209.2 MB)** — fast hybrid conv+attention backbone, native bounding-box grounding (note LFM Open License v1.0 for commercial use).
     - **`SmolVLM2-256M` (ONNX/GGUF, Apache 2.0)** — smallest permissive VLM alternative.
   - Keep `Qwen3.5-0.8B` optional for backwards compatibility only if already downloaded.

**Phase 3 Gate:** Run ablation unit tests and confirm zero feature mismatch errors and fast scan `< 200 ms`, OpenCV `< 100 ms`. Commit: `feat(v3): add 22+ rules, OpenCV visual engine, YOLO11n hook, and v3 training pipeline`.

---

## 5. Phase 4 — Rule-Based Summarizer & 3-Stage Chained Prompt Agent

### 5.1 Zero-Token Rule-Based Summarizer (`backend/detection/summarizer.py`)
Must run in **< 5 ms offline with zero API calls** and attach directly to every `ScanResponse`:
- **Executive Verdict:** 1–2 sentence plain-English summary derived deterministically from risk score, top categories, and site class (e.g., *"High Risk (72/100) on Shopping page: 2 urgency/scarcity pressure cues and 1 pre-selected add-on detected. Double-check cart totals and ignore countdown timers."*).
- **Per-Category Counts & Severity Rollup:** `{category, count, max_severity, top_evidence}`.
- **Modality Agreement Summary:** Shows how many findings were confirmed by multiple independent signals (e.g., *"3/4 findings corroborated by ≥2 detectors"*).
- **Consumer Action Checklist:** Mapped rule-based tips per detected category (e.g., `sneaking_and_hidden_costs` -> *"Inspect cart add-ons before paying"*).

### 5.2 3-Stage Chained Prompt Router (`backend/detection/agent_chain.py`)
Used **only** when the user requests Deep AI Verification (Local VLM or Opt-In Cloud API):

1. **Gate 0 — Local Triage Filter (0 tokens):**
   - Skip clean pages (`risk_score < 10` and no ambiguous ML hits).
   - Skip already-certain rule matches (`conf >= 0.90` with `>= 2` agreeing modalities).
   - Check SQLite cache by `(normalized_text_hash, layout_signature)` — return cached result immediately if hit (**0 tokens**).
2. **Stage 1 — Compact Text Triage Prompt (~150 tokens, text-only):**
   - Input: only suspicious element text + sibling button text + rule hints.
   - Output Pydantic JSON: `{"suspicious": bool, "likely_category": str, "need_vision": bool, "reason": str}`.
   - If `suspicious == false`, stop early (saves Stage 2 image tokens!).
3. **Stage 2 — Cropped-ROI Visual Verification Prompt (~350 tokens, 512px JPEG crop):**
   - Triggered **only** if `need_vision == true`.
   - Verifies rendered visual asymmetry, fake close icons, dimmed modals, strikethrough pricing, or disguised ads.
   - Anti-hallucination guard: discard any selector not present in the live DOM snapshot.
4. **Stage 3 — Grounded Explanation & Cache Write (~120 tokens):**
   - Produces a concise 1-sentence explanation + actionable consumer tip.
   - Writes result to SQLite `explanation_cache` table with token count & latency metrics so Phase 6 can prove token savings.

### 5.3 Multi-Provider API Key Manager
- Popup & backend support: `Local-Only` *(default)*, `Gemini Flash`, `Groq`, `NVIDIA NIM`, `OpenRouter`.
- Add `POST /api/v1/config/test_provider` to verify key connectivity safely without sending page content.
- Display an unambiguous badge in popup: **`LOCAL ONLY`** (green) vs. **`CLOUD OPT-IN`** (amber).

**Phase 4 Gate:** Unit test `summarizer.py` (offline) and `agent_chain.py` (mocked responses + cache hit verification + anti-hallucination pruning). Commit: `feat(v3): add zero-token rule summarizer and 3-stage chained prompt router`.

---

## 6. Phase 5 — Background Scanning, Screenshot Reliability & Interactive Highlighting

### 6.1 Fix Background Scanning Interruptions (`extension/background.js`)
- Persist active scan state per `tabId` in `chrome.storage.session` (survives MV3 30-second service worker sleep).
- Key requests by `(tabId, url, dom_hash)` with `AbortController` so stale scans cancel cleanly when navigating or switching tabs.
- Re-scan smoothly on SPA route changes (`history.pushState`, `replaceState`, `popstate`) and debounced `MutationObserver` (600 ms).

### 6.2 Fix Screenshot Capture Reliability (`extension/background.js`)
- Wrap `chrome.tabs.captureVisibleTab` in a serialized mutex queue enforcing `>= 600 ms` delay between calls (avoids Chrome's rate-limit errors).
- Before capturing middle tiles in multi-scroll captures, temporarily hide `position: fixed / sticky` headers/footers and restore them immediately in a `finally` block.
- Encode screenshots as **JPEG quality `0.75`, max width `1024 px`** (dramatically smaller & faster than lossless PNG).
- Add explicit retry + graceful fallback to DOM-only scan if the tab is a restricted URL (`chrome://`, Chrome Web Store, PDF viewer).

### 6.3 Interactive Highlighting & Rendering (`extension/content.js` + `popup.js`)
- Render all overlays inside an isolated **Shadow DOM host** (`#ethical-eye-overlay-host`) so host website CSS cannot break badges or tooltips.
- Support:
  - **Severity color coding** (High = Red, Medium = Amber, Low = Blue/Slate) + toggleable **Highlight Dimmer** switch.
  - **Click-to-Focus & Pulse:** Clicking any finding in the popup smoothly scrolls the page to the element and pulses its outline.
  - **Modality Evidence Pills** inside each tooltip: `[DOM]`, `[Text]`, `[UI]`, `[Vision]`, `[AI]`.
  - **Inline One-Click User Feedback:** `Confirm`, `False Positive`, and `Ignore on This Site` buttons wired to `/api/v1/feedback` + local site allowlist.
  - **Rule-Based Summary Banner** at the top of the popup showing the deterministic verdict, risk score gauge, modality counts, and consumer action checklist **instantly** (no waiting for AI).

**Phase 5 Gate:** Manually test in Chrome/Edge on 5 dynamic sites (including Amazon/Flipkart SPA navigation, tab switching, scrolling, and modal popups). Verify zero console errors, zero interrupted scans, and crisp Shadow DOM highlights. Commit: `fix(v3): stabilize MV3 background scanning, screenshots, and Shadow DOM highlighting`.

---

## 7. Phase 6 — Per-Website Evaluation, Ablation & Comparative Report

Create `ml/evaluate_v3.py` to generate reproducible evaluation artifacts under `documentation/v3/`:

1. **`per_website_metrics.csv` & `.md`:** Accuracy, Precision, Recall, F1, ROC-AUC, Mean Latency, and detected dark pattern breakdown **for every tested website (18–24 sites across 6 classes)**.
2. **`component_ablation.csv` & `.md`:** Evaluate each modality individually and combined on the exact same held-out test set:
   - `Rules Only (Tier 0)`
   - `Text ML Only (Tier 1A)`
   - `UI Geometry GBDT Only (Tier 1B)`
   - `OpenCV (+ YOLO11n) Visual Only (Tier 2)`
   - `Local VLM / Chained AI Only (Tier 3)` *(labeled honestly as real vs. skipped)*
   - `Full Hybrid Fusion (v3.0)`
3. **`prompt_optimization_report.md`:** Compare single-shot full-page prompt vs. 3-stage chained prompt router (tokens/page, API calls/page, cache hit rate, latency).
4. **`v2_vs_v3_comparison.md`:** Side-by-side table showing measurable deltas against the v2.0 baseline (F1, precision, recall, latency, RAM, repo size, rule count, screenshot reliability).

**Phase 6 Gate:** All scripts run end-to-end from raw dataset files with zero hardcoded/placeholder numbers. Commit: `docs(v3): add per-website metrics, ablation matrix, and v2-vs-v3 comparison`.

---

## 8. Phase 7 — Final Testing, Size Audit & Presentation Readiness

1. **Automated Tests:**
   ```bash
   pytest -v tests/
   node --check extension/*.js
   ```
   Target: **100% pass rate, 0 regressions**.
2. **Repository & Extension Size Verification:**
   - Verify repo size (excluding `models/` and `.git`) is **well under 500 MB** (`du -sh`).
   - Verify `extension/` unpacked folder alone is **< 5 MB**.
3. **Documentation Sync:**
   - Update `README.md` with accurate directory tree, actual rule count (auto-synced with `RULES_REGISTRY`), real v3.0 metrics, privacy opt-in instructions, and setup guide.
4. **Final Commit & PR Summary:**
   - Keep `main` clean. Present a clear diff summary, test log, size report, and presentation-ready charts from `documentation/v3/` before asking the user whether to merge `feat/v3-multimodal-upgrade` into `main`.

---

## Quick Status Tracker (Agent Must Check Off As It Goes)

- [ ] Phase 0: `v2.0-baseline` tag created, `feat/v3-multimodal-upgrade` branch active, baseline logged
- [ ] Phase 1: Version `3.0.0`, `is_deceptive` fix, shared `ui_features.py`, local-first default, slim deps
- [ ] Phase 2: Shadow DOM + SPA extraction, 6-class 18–24 website dataset created & privacy-checked
- [ ] Phase 3: 22+ DOM rules, OpenCV visual engine, YOLO11n hook, v3 training & fusion weights, optional fast VLM adapter
- [ ] Phase 4: Zero-token rule summarizer, 3-stage chained prompt router with SQLite cache, multi-provider API manager
- [ ] Phase 5: Reliable MV3 background scanning, JPEG screenshot queue, Shadow DOM interactive highlights
- [ ] Phase 6: Per-website metrics, component-wise ablation, prompt token savings, `v2_vs_v3_comparison.md`
- [ ] Phase 7: Full test pass, `<500 MB` repo verified, `README.md` updated, ready for user merge approval
