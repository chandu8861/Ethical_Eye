# AGENT_HARD_VERIFY_AND_FIX.md — Zero-Shortcut Debugging & Proof Protocol

> **STOP & READ FIRST.** Your previous verification report was **NOT accepted** because:
> 1. `#ethical-eye-overlay-host` was **NOT present** on the live page — meaning the extension's highlighting/overlay **failed silently or never ran**.
> 2. Only Wikipedia was screenshot; **no deceptive real websites were verified with visible highlights**.
> 3. All 24 files in `datasets/evaluation/site_samples/` are **synthetic fixtures**, not real captures.
> 4. You marked verification "complete" without fixing the broken overlay host or proving popup/feedback/screenshot/SPA flows end-to-end.
>
> **Do NOT declare completion until every HARD ASSERTION below exits with code `0` and produces raw evidence files.** Stay on `feat/v3-multimodal-upgrade`. Never touch `main`.

---

## HARD RULES (Breaking Any = Automatic Failure)

1. **Missing `#ethical-eye-overlay-host` is a P0 bug, NOT a footnote.** You MUST diagnose why it did not mount, fix the extension code, commit the fix, and re-run until it mounts and highlights real DOM elements.
2. **NO silent fallbacks or Wikipedia-only checks.** You MUST prove the extension highlights real dark patterns on BOTH:
   - A **local multi-pattern test fixture server** (`http://127.0.0.1:8765`) containing real confirmshaming, countdown timer, pre-checked add-on, asymmetric cookie banner, disguised ad, and trick wording (eliminates bot-blocking excuses).
   - **At least 6 real public websites** across different categories (Shopping, Travel, Education, Finance, Utility/SaaS, News) + 2 benign controls (`wikipedia.org`, `developer.mozilla.org`).
3. **Every test script MUST use hard `assert` statements that `sys.exit(1)` on failure.** Do not wrap assertions in `try/except pass`.
4. **Paste exact raw command output, SQLite row counts, and screenshot filenames** into `documentation/v3/HARD_VERIFICATION_PROOF.md`. No summarizing without proof.
5. **Repo size budget remains `< 500 MB`** (excluding `.git`, `.venv`, `models/`). Keep temporary screenshots compressed (JPEG q=75).

---

## STEP 1 — Diagnose & Fix Why `#ethical-eye-overlay-host` Failed to Mount

Inspect these files immediately and record the root cause before editing:
- `extension/manifest.json` — verify `content_scripts` matches, `run_at`, `permissions`, `host_permissions`, and MV3 syntax.
- `extension/content.js` — check top-level syntax/runtime errors, whether `init()` waits for backend health or silently aborts, whether `#ethical-eye-overlay-host` is only created when `findings.length > 0` vs always, and check Shadow DOM creation logic.
- `extension/background.js` — check `chrome.runtime.lastError`, service worker registration, message passing (`ANALYZE_DOM`), and CORS/fetch errors to `http://127.0.0.1:8000`.
- `backend/main.py` — confirm CORS allows `chrome-extension://*` and `POST /api/v1/scan` accepts the exact JSON shape sent by `content.js` (check for 422 Pydantic validation mismatches!).

**Fix the root cause(s), commit cleanly:**
`fix(v3): ensure Shadow DOM overlay host mounts and renders highlights reliably`

---

## STEP 2 — Write & Run Hard-Assertion Playwright E2E Script (`scripts/verify_extension_live.py`)

Create a **real** Playwright test script (non-headless Chromium with `--load-extension`, or `xvfb-run` on headless Linux) that starts both:
- `uvicorn backend.main:app --host 127.0.0.1 --port 8000`
- A local HTTP fixture server on `http://127.0.0.1:8765` serving **3 rich HTML test pages** (`shopping_dark.html`, `cookie_saas_dark.html`, `benign_clean.html`) containing realistic dark patterns (countdown timer, `"Only 1 left"`, pre-checked insurance checkbox, `"No thanks, I hate saving"` confirmshaming, asymmetric Accept/Reject cookie modal, disguised ad/download button, double-negative checkbox, tiny `<11px` auto-renewal fine print).

Your script **MUST assert ALL of the following (exit 1 on any failure):**

```python
# 1. Backend health & version
assert health["status"] == "ok" or health["status"] == "healthy"
assert health["version"] == "3.0.0"

# 2. Extension service worker is alive with zero uncaught errors
assert len(service_worker_errors) == 0

# 3. On http://127.0.0.1:8765/shopping_dark.html:
assert page.locator("#ethical-eye-overlay-host").count() == 1
shadow_count = page.evaluate("""() => {
  const host = document.querySelector('#ethical-eye-overlay-host');
  return host && host.shadowRoot ? host.shadowRoot.querySelectorAll('[data-ee-highlight], .ee-highlight, .ee-badge').length : 0;
}""")
assert shadow_count >= 3, f"Expected >=3 visible highlights in Shadow DOM, got {shadow_count}"
# Save screenshot showing VISIBLE highlights:
# documentation/v3/hard_proof/01_fixture_shopping_highlighted.jpg

# 4. Trigger click-to-focus / tooltip & verify modality pills + feedback buttons exist inside Shadow DOM
# Click "False Positive" button inside tooltip -> assert POST /api/v1/feedback returns HTTP 200
# Query SQLite directly -> assert feedback row count increased by >= 1

# 5. Open extension popup page (chrome-extension://<ext_id>/popup.html):
# Assert risk score > 0, rule-based summary text is non-empty, "LOCAL ONLY" badge is visible

# 6. Double-call screenshot capture back-to-back (< 200 ms apart):
# Assert BOTH complete without MAX_CAPTURE_VISIBLE_TAB_CALLS_PER_SECOND error
# Assert output is JPEG, non-blank, width <= 1024 px

# 7. SPA navigation & scroll test:
# Scroll down 1500px, then navigate to /cookie_saas_dark.html, then /benign_clean.html
# Assert stale highlights from shopping_dark.html are cleared on benign_clean.html
# Assert benign_clean.html has 0 high-severity false positives

# 8. Privacy check (zero outbound cloud calls when cloud_opt_in=false):
# Monitor Playwright/backend network requests -> assert 0 external AI API requests (nvidia/openrouter/openai/gemini/groq)
```

---

## STEP 3 — Real Live Website Sweep (At Least 6 Live Sites + 2 Controls)

Now run the **working** extension against **real public URLs** (NOT just Wikipedia and NOT synthetic fixtures). Attempt at least:
1. `https://www.amazon.in/s?k=wireless+headphones` *(Shopping)*
2. `https://www.flipkart.com/search?q=running+shoes` *(Shopping)*
3. `https://www.booking.com` *(Travel)*
4. `https://www.udemy.com` *(Education)*
5. `https://www.policybazaar.com` or `https://groww.in` *(Finance)*
6. `https://www.canva.com` or `https://www.adobe.com` *(Utility/SaaS)*
7. `https://www.theguardian.com` or `https://www.ndtv.com` *(News — cookie/ad banners)*
8. `https://en.wikipedia.org/wiki/Dark_pattern` *(Benign Control)*
9. `https://developer.mozilla.org/en-US/docs/Web/API` *(Benign Control)*

For **each reachable site** (skip only if a real CAPTCHA/Cloudflare/403 blocks it, and document the exact HTTP status/block reason):
- Wait for page load + extension scan completion (poll up to 10 s).
- Record exact:
  - `URL`, `HTTP status`, `DOM elements extracted`, `Scan latency (ms)`, `OpenCV latency (ms)`, `Risk score`, `Total findings`, `Categories detected`, `Exact selectors highlighted`, `#ethical-eye-overlay-host present? (yes/no)`, `Shadow DOM highlight count`, `Console errors`.
- Save **1 JPEG screenshot per reachable site** under `documentation/v3/hard_proof/live_<site>.jpg`.
- Save **1 real sanitized DOM capture JSON per reachable site** under `datasets/evaluation/live_captures/<site>.json` (replacing/supplementing the old synthetic-only claim clearly!).

---

## STEP 4 — Chained Prompt Router & Local Vision Truth Check

1. **Test `backend/detection/agent_chain.py` with real code execution (save stdout):**
   - Feed 5 items: 1 clean benign button, 1 high-confidence rule hit (`conf >= 0.90`), 3 ambiguous snippets.
   - Assert Gate 0 skips the benign & high-confidence items (`0` tokens).
   - Assert Stage 1 returns strict Pydantic JSON (`suspicious`, `likely_category`, `need_vision`).
   - Assert Stage 2 only runs when `need_vision == true` and passes a **cropped ROI JPEG (`<= 512 px`)**, NOT full page.
   - Run the exact same ambiguous item a second time -> assert **SQLite `explanation_cache` HIT (`0` tokens)**.
   - Report measured token reduction vs. a full-page single-shot prompt.
2. **Be 100% honest about `models/`:**
   - Do **not** claim YOLO or a new local VLM is "active" if the weights aren't on disk.
   - Clearly label: `OpenCV = ACTIVE (real)`, `YOLO11n = NOT DOWNLOADED (fallback)`, `LFM2.5-VL / SmolVLM2 = NOT DOWNLOADED (fallback)`, `Qwen3-VL-0.8B = NOT DOWNLOADED (4 tests skipped)`.

---

## STEP 5 — Produce `documentation/v3/HARD_VERIFICATION_PROOF.md`

Only after **Step 2 exits `0`** and **Step 3 finishes**, write `documentation/v3/HARD_VERIFICATION_PROOF.md` containing:
1. Root cause of why `#ethical-eye-overlay-host` failed before + exact commit SHA that fixed it.
2. Exact command & exit code of `scripts/verify_extension_live.py`.
3. Exact SQLite row counts proving `/api/v1/feedback` and `explanation_cache` writes persisted.
4. Full live-website results table (real sites, highlight counts, latencies, selectors, screenshots saved).
5. Honest model inventory table + offline vs. live evaluation separation.
6. Final `pytest -v tests/` output + `node --check extension/*.js` output + exact repo/extension size.
7. Explicit `PASS` / `FAIL` / `BLOCKED` line for every requirement — **zero spin, zero excuses.**

Commit everything cleanly on `feat/v3-multimodal-upgrade` and **stop without merging to `main`**.
