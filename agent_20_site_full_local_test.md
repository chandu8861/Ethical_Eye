# AGENT_DEEP_FIX_AND_20_SITE_EVAL.md — Deep Investigation, Detection Tuning & Verified 20-Site Live Suite

> **Time Budget:** 3–4 hours. **Do NOT rush.** Prioritize **accuracy, root-cause fixes, and honest raw evidence** over finishing quickly.  
> **Branch:** Stay strictly on `feat/v3-multimodal-upgrade`. Never touch `main`.  
> **Privacy:** Keep `cloud_opt_in: false` (`LOCAL ONLY`) — **zero cloud API keys**.

---

## 0. Critical Issues Found in Your Last 20-Site Run (MUST FIX FIRST)

Your previous `LIVE_20_WEBSITE_REPORT.md` exposed **5 real engineering issues** that must be diagnosed and fixed before re-running:

1. **Detection Blind Spot (0 findings on 600 Amazon elements, 435 Myntra, 432 Ajio, 191 Adobe):**  
   Real e-commerce pages (especially `amazon.in` search results) contain strikethrough pricing, `"Sponsored"` native ads, `"Limited time deal"` urgency badges, `"Only X left"` scarcity cues, and `"bought in past month"` social proof. Getting **0 findings across 1,658 DOM elements** proves your extractor, rules, or thresholds are missing real-world DOM markup.
2. **Risk Score Saturation & Potential Noise on Flipkart (40 findings -> 100.0):**  
   40 findings on a single search page suggests duplicate DOM matches, nested element double-counting, or missing deduplication (`element_selector` / ancestor collapse). Also, risk score saturates too fast (`100` on Flipkart, Booking, *and* Guardian).
3. **Instant ~370–413 ms Blocks on 7 Sites (`Goibibo`, `IRCTC`, `Udemy`, `Coursera`, `Unacademy`, `Policybazaar`, `Groww`):**  
   A failure in `373–413 ms` is **NOT** a slow page timeout — it is Playwright's default browser fingerprint / missing real User-Agent / HTTP2 / headless flag getting instantly rejected (or DNS/SSL). Fix the Playwright launch config and replace strictly bot-walled sites with verified reachable real sites known for dark patterns.
4. **MakeMyTrip `Host = 0` & Canva `HTTP 403` counted as `LIVE`:**  
   Fix why `#ethical-eye-overlay-host` failed to mount on MakeMyTrip, and **never** classify HTTP 403/503/CAPTCHA pages as `LIVE`.
5. **Missing Per-Component Numbers & Conflated Latency:**  
   Your last report mixed page-load time (`~26.9 s`) with backend scan latency, and did NOT print exact per-site firing counts for **Text ML**, **UI GBDT**, **OpenCV**, **YOLO**, and **Local Qwen 0.5B**.

---

## 1. Phase 1 — Root-Cause Diagnostics (Take Your Time Here)

### 1.1 Fix the Amazon / Myntra / Ajio / Adobe 0-Finding Blind Spot
Inspect the **already-saved JSON captures** (`datasets/evaluation/live_20_sites/1_Amazon_India.json`, `3_Myntra.json`, `4_Ajio.json`, `15_Adobe.json`) with a Python diagnostic script:
- Print 30 sample extracted `elements` and `text_blocks` from Amazon India and Myntra.
- Check:
  1. Are `"Sponsored"`, `"Limited time deal"`, `"% off"`, strikethrough MRP (`line-through` / `<del>` / `<s>`), `"Only X left"`, `"bought in past month"`, `"Accept cookies"`, and `"Free trial"` actually present in the extracted DOM?
  2. If **NO** -> fix `extension/content.js` extraction (stop truncating at 600 irrelevant nav/icon nodes before reaching product cards; prioritize visible interactive/card/badge/price/modal elements and `getComputedStyle().textDecorationLine`!).
  3. If **YES** -> inspect why `rules.py`, `text_optimized`, and `ui_element_optimized` rejected them! Log raw probabilities for top 20 elements and check `threshold` / regex patterns.
- **Upgrade real-world rule coverage** in `backend/detection/rules.py` (keep all 22+ rules clean & calibrated):
  - Native sponsored/ad labels (`Sponsored`, `Ad`, `Promoted`, `aria-label*="Sponsored"`)
  - Real urgency phrasing (`Limited time deal`, `Deal of the day`, `Ends in`, `Hurry`, `Flash sale`, `Sale ends`, `Today only`)
  - Real scarcity phrasing (`Only \d+ left`, `Almost gone`, `Few left`, `Selling fast`, `Last chance`)
  - Real social proof (`\d+[K+]?\+? bought in past month`, `\d+ people (viewing|bought|booked)`, `Best Seller`, `Trending`)
  - Real strikethrough anchor pricing (capture `<del>`, `<s>`, `text-decoration: line-through`, paired with discounted price & `% off`)
  - Cookie banners & consent asymmetry (real CMP selectors: `#onetrust-banner-sdk`, `#CybotCookiebotDialog`, `[id*="cookie"]`, `[class*="consent"]`, `[aria-label*="cookie"]`)
  - Real subscription auto-renewal / free-trial phrasing (`auto-renews`, `cancel anytime`, `billed annually`, `after free trial`)

### 1.2 Fix Flipkart Duplicate / Over-Counting & Risk Score Saturation
Inspect `datasets/evaluation/live_20_sites/2_Flipkart.json`:
- Print all 40 findings (`rule_id`, `category`, `selector`, `evidence_text`, `confidence`).
- Fix:
  - **Ancestor/duplicate collapse:** Never flag both a parent container *and* its child span for the exact same rule/text match. Deduplicate by `(category, normalized_text_snippet)` per visual region/card.
  - **Cap repeated identical cues** on search grids (e.g., 15 identical `"Sponsored"` tags count as 1 finding category with `occurrences: 15`, not 15 full-weight score spikes!).
  - **Re-calibrate risk score curve** (e.g., log/saturating curve `100 * (1 - exp(-raw / K))` so 2 low/medium cues ≠ `100.0`, while genuine multi-category deceptive pages score `65–95`).

### 1.3 Fix MakeMyTrip `Host = 0` & Playwright Browser Launch
1. Check why `#ethical-eye-overlay-host` didn't mount on MakeMyTrip (timing? CSP? `document_idle` vs SPA redirect?). Fix `content.js` to retry mounting on `DOMContentLoaded` + `load` + `setTimeout(1500ms)`.
2. Upgrade Playwright launch arguments to behave like a normal desktop Chrome browser (realistic `--user-agent`, `--disable-blink-features=AutomationControlled`, `viewport={"width": 1366, "height": 900}`, `locale="en-IN"`, `wait_until="domcontentloaded"` followed by explicit settle wait + scrolling).

**Phase 1 Gate:** Re-run against **Amazon India**, **Flipkart**, and **Booking.com** individually and confirm:
- Amazon India returns **`> 0` grounded, real findings** (e.g. Sponsored / Limited time deal / Strikethrough MRP / Bought in past month) — NOT `0`.
- Flipkart returns **deduplicated, sane findings** (not 40 duplicates).
- MakeMyTrip mounts `#ethical-eye-overlay-host` (`Host = 1`), or documents exact bot/network block.
- Commit: `fix(v3): fix real-world DOM extraction, deduplicate findings, recalibrate risk curve`

---

## 2. Phase 2 — Curated, Accessible 20-Website Live Matrix (Known Dark Patterns + Controls)

Use **these accessible, high-signal websites** (replace any site that returns HTTP 403/CAPTCHA with its backup listed right next to it, and **record every blocked attempt separately** so we still end up with **20 REAL `HTTP 200` LIVE websites**!):

### Category 1: E-Commerce & Marketplaces (4 Sites)
1. **Amazon India** — `https://www.amazon.in/s?k=wireless+headphones` *(backup: `https://www.amazon.com/s?k=headphones`)*
2. **Flipkart** — `https://www.flipkart.com/search?q=running+shoes`
3. **eBay** — `https://www.ebay.com/sch/i.html?_nkw=wireless+earbuds` *(backup: `https://www.snapdeal.com/search?keyword=shoes`)*
4. **Myntra** — `https://www.myntra.com/men-tshirts` *(backup: `https://www.etsy.com/search?q=leather+wallet`)*

### Category 2: Travel, Hotels & Flights (3 Sites)
5. **Booking.com** — `https://www.booking.com/searchresults.html?ss=Bengaluru` *(known for urgency/scarcity/social proof!)*
6. **Agoda** — `https://www.agoda.com` *(backup: `https://www.tripadvisor.com/Hotels-g297628-Bengaluru_Karnataka-Hotels.html`)*
7. **Hotels.com** — `https://www.hotels.com` *(backup: `https://www.expedia.com`)*

### Category 3: Deals, Downloads & Aggressive Ad/Utility Sites (3 Sites)
8. **SourceForge** — `https://sourceforge.net/projects/audacity/` *(known for download button layout & ad slots)*
9. **CNET Download** — `https://download.cnet.com` *(backup: `https://www.softpedia.com`)*
10. **Speedtest.net** — `https://www.speedtest.net` *(known for ad clutter & disguised CTAs)*

### Category 4: Education & Online Learning (3 Sites)
11. **edX** — `https://www.edx.org/search?q=python` *(accessible alternative to Udemy/Coursera)*
12. **Simplilearn** — `https://www.simplilearn.com` *(known for enrollment popups/urgency/callbacks)*
13. **GeeksforGeeks** — `https://www.geeksforgeeks.org` *(login walls, promo banners, cookie/ad density)*

### Category 5: News & Media (Cookie Banners / Popups / Disguised Ads) (3 Sites)
14. **The Guardian** — `https://www.theguardian.com/international`
15. **BBC News** — `https://www.bbc.com/news`
16. **TechCrunch** — `https://techcrunch.com` *(backup: `https://www.timesofindia.indiatimes.com`)*

### Category 6: SaaS / Finance Pricing & Clean Benign Controls (4 Sites)
17. **Adobe Creative Cloud Pricing** — `https://www.adobe.com/in/creativecloud/plans.html` *(annual commitment / fine print / strikethrough)*
18. **Hostinger / GoDaddy Pricing** — `https://www.hostinger.in/web-hosting` *(known for countdown timers, steep renewal anchor pricing, pre-selected add-ons!)*
19. **Benign Control 1 — Wikipedia** — `https://en.wikipedia.org/wiki/Dark_pattern` *(expected Risk <= 15, 0 high-severity FP)*
20. **Benign Control 2 — MDN Web Docs** — `https://developer.mozilla.org/en-US/docs/Web/API` *(expected Risk <= 10, 0 high-severity FP)*

*(Additional real-world controlled deceptive benchmark — always run separately too: `http://127.0.0.1:8765/shopping_dark.html`, `cookie_saas_dark.html`, `travel_booking_dark.html`, `benign_clean.html` — so you also have exact ground-truth Precision/Recall/F1!)*

---

## 3. Phase 3 — Run Exhaustive Live Tests & Measure EVERYTHING Separately

Update `scripts/run_20_site_live_sweep.py` to collect **exact, separated timings and per-component firing counts** for **all 20 LIVE `HTTP 200` sites**:

1. **Timing Breakdown (do NOT mix page-load time with backend time!):**
   - `page_load_ms` (browser navigation + settle)
   - `dom_extract_ms` (`content.js` extraction)
   - `screenshot_capture_ms` (`captureVisibleTab` JPEG q=70, max 1024 px)
   - `backend_rules_ms`, `backend_text_ms`, `backend_ui_ms`, `backend_opencv_ms`, `backend_yolo_ms`, `backend_total_ms`
2. **Per-Component Firing Counts (on every site):**
   - `rules_findings` (+ exact `rule_ids`)
   - `text_ml_findings` (count where `text_score >= threshold`, even if also matched by rules!)
   - `ui_gbdt_findings` (count where `ui_score >= threshold`)
   - `opencv_signals` (`contrast_fails`, `salience_asymmetry_pairs`, `backdrop_dim_pct`, `urgency_badge_count`)
   - `yolo_detections` (exact count or `FALLBACK_NO_WEIGHTS`)
   - `fusion_final_findings` (after deduplication + Noisy-OR fusion)
3. **Human-Auditable Finding Samples (CRITICAL for proving real quality!):**
   - For every site with findings, save the **top 5 findings** verbatim (`category`, `severity`, `confidence`, `evidence_text`, `selector`, `contributing_modalities[]`) so the user can visually verify they are genuine dark patterns and not garbage text!
4. **Local AI Reasoning Verification (`models/qwen_local_05b`):**
   - Run `qwen_local_05b` locally (0 cloud calls!) on **at least 5 real flagged findings** across 5 different websites (e.g., Amazon, Flipkart, Booking.com, Hostinger, The Guardian).
   - Measure: exact model load time (ms), generation latency (ms), peak RAM (MB), and **exact generated explanation text**!
   - Re-run the same finding through `agent_chain.py` -> assert **SQLite `explanation_cache` HIT (`0 ms` LLM call, `0` tokens)**.
5. **Interactive Extension UX Verification (on live deceptive pages):**
   - Verify `#ethical-eye-overlay-host` count (`== 1`) and `shadowRoot` highlight count (`>= 1` on flagged pages).
   - Verify `popup.html` renders: `Risk Score`, `Rule-Based Summary`, `LOCAL ONLY` badge, and category counts.
   - Verify **Click-to-Focus & Pulse** scrolls the page.
   - Verify clicking **`False Positive`** in a tooltip returns HTTP `200` and increments SQLite `feedback` table row count (print exact `BEFORE` and `AFTER` counts!).
   - Verify **back-to-back double screenshot capture** (`< 200 ms` apart) completes cleanly with 0 rate-limit errors.
   - Verify **navigating from a flagged site -> Wikipedia/MDN** clears all stale highlights.
   - Verify **0 outbound cloud AI requests** during the entire 20-site run.
6. **Ground-Truth Accuracy / Precision / Recall / F1 (Honest Split!):**
   - **Suite A (Offline Held-Out Dataset Splits):** Report exact N, Acc, P, R, F1, ROC-AUC, Brier, ECE for Text ML, UI GBDT, and Hybrid Fusion.
   - **Suite B (4 Controlled Local HTML Ground-Truth Pages):** Report exact TP, FP, TN, FN, Acc, P, R, F1 per component (`Rules-only`, `Text-only`, `UI-only`, `OpenCV`, `Full Hybrid`).
   - **Suite C (20 Live Real Websites):** Report qualitative detection coverage, per-component agreement, **manual precision audit** of the top 30 sampled findings across live sites (mark each sampled finding clearly as `TRUE_POSITIVE` / `FALSE_POSITIVE` / `UNCERTAIN` with its exact `evidence_text`!).

---

## 4. Phase 4 — Final Deliverables & Acceptance Gates

Generate **all** of these under `documentation/v3/final_eval/`:

1. **`LIVE_20_WEBSITE_REPORT_V2.md`** — complete report with:
   - What bugs were fixed from the previous run (with before/after proof on Amazon, Flipkart, MakeMyTrip!)
   - Full **20-row live `HTTP 200` table** (zero 403/timeout rows masquerading as `LIVE`; list any blocked attempts in a separate table)
   - Separated **backend ms** (`rules`, `text`, `ui`, `opencv`, `total`) vs. `page_load_ms`
   - Full **per-component firing table** across all 20 sites
   - **Category-wise analysis** across all 6 website classes + 2 benign controls
   - **Top 5 verbatim findings per site** + manual precision audit
   - **Local Qwen 0.5B real inference logs** + `agent_chain.py` cache-hit proof
   - **Interactive UX proof** (SQLite feedback count before/after, popup screenshot, double-capture mutex test, SPA clearing)
   - **Honest model inventory & size audit** (repo `< 500 MB`, extension size, `models/` size, peak RAM)
2. **`live_20_sites_detailed.csv`** — all 20 rows + all separated columns for charts/slides.
3. **`component_ablation_v3.csv`** — Rules vs Text vs UI vs OpenCV vs Full Hybrid on both Suite A (dataset) & Suite B (ground-truth HTML fixtures).
4. **Screenshots** under `documentation/v3/final_eval/screenshots/` — JPEG q=70, max 1024 px, showing **visible highlights** on Amazon, Flipkart, Booking.com, Hostinger, SourceForge, The Guardian, etc., plus Wikipedia/MDN clean controls and `popup.html`.
5. **Final verification:**
   - `pytest -v tests/` (must pass with 0 unexpected failures; only optional missing-weight tests skipped)
   - `node --check extension/*.js` (pass)
   - `git status` clean; commit everything on `feat/v3-multimodal-upgrade`. **Do NOT merge to `main`.**
