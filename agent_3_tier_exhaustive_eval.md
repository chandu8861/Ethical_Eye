# AGENT_3_TIER_EXHAUSTIVE_EVAL.md — 3-Level Severity Evaluation Plan (High / Moderate / Okay)

> **Objective:** Exhaustively evaluate **Ethical Eye v3.0** (`feat/v3-multimodal-upgrade`, **never touch `main`**) across **3 severity levels** (**High**, **Moderate**, **Okay/Clean**), **6–7 distinct website classes per level**, and **5–6 top websites per class** (~90–108 target test cases).  
> Compare **Actual ground-truth expectation** vs. **Product output** on every single case, fall back cleanly to labeled **dataset benchmarks** whenever a live site blocks access (tagged separately — never mixed!), and produce presentation-ready confusion matrices, calibration plots, CSVs, and Markdown reports.

---

## 0. Ground Rules (Strict Integrity)

1. **Stay on `feat/v3-multimodal-upgrade`**, `cloud_opt_in: false` (`LOCAL ONLY`, zero cloud API calls).
2. **Tag every test case's exact source:**
   - `LIVE` — Real `HTTP 200` browser visit with Playwright + unpacked `extension/`.
   - `BLOCKED -> DATASET_REF` — Site blocked automation (CAPTCHA/403/login wall); log the exact HTTP status/block reason, then evaluate a matched **dataset sample** (EC-DarkPattern / WIPI / Real-UI / controlled HTML fixture) tagged explicitly as `DATASET_REF` so metrics stay honest.
3. **Never tune the rules to cheat the test set.** Run the evaluation **first** to expose real blind spots; if you fix bugs afterward, report **Before** and **After** separately.
4. **Disk hygiene:** Save screenshots as compressed JPEG (`quality=65`, `max_width=960`) or keep only representative captures per class so total repo size stays **well under 500 MB** (excl. `.git`, `.venv`, `models/`).
5. **Expected Risk Score Mapping (Calibration Target):**
   - **Level 1 — HIGH / Critical:** Expected Risk **`66–100`** (Red / High) — high-alert financial loss, aggressive coercion, disguised traps.
   - **Level 2 — MODERATE / Manipulative:** Expected Risk **`26–65`** (Amber / Moderate) — privacy/cookie pressure, email harvesting, nagging, cancellation friction.
   - **Level 3 — OKAY / Clean Control:** Expected Risk **`0–25`** (Green / Low) — genuine transparent websites with minimal/zero dark patterns.

---

## 1. Test Matrix Architecture (3 Levels × 6 Classes × 5 Websites = 90 Cases)

*(Target 5–6 websites per class; swap in accessible backups or `DATASET_REF` if blocked by login/CAPTCHA, and expand up to 6–7 classes if time allows.)*

### LEVEL 1 — HIGH / Critical Deception (Financial Loss, Aggressive Coercion, Disguised Traps)
*Expected Product Verdict: **High Risk (66–100)** | Focus: Recall & False Negative reduction*

| Class | 5–6 Target Top Websites | Primary Real-World Deceptive Patterns ("Actual") |
|---|---|---|
| **1A. E-Commerce Flash Sales & Marketplaces** | `amazon.in`, `flipkart.com`, `ajio.com`, `myntra.com`, `temu.com`, `shein.com` | Fake/rolling countdown timers, `"Only 1 left"` scarcity, strikethrough anchor MRP, sponsored disguised results, sneak-into-basket warranties |
| **1B. Travel, Hotels & Airline Booking** | `booking.com`, `agoda.com`, `makemytrip.com`, `hotels.com`, `expedia.com`, `trip.com` | High-pressure `"X people looking"`, `"Last room left"`, pre-checked travel insurance, late drip fees/taxes, confirmshaming decline links |
| **1C. Web Hosting, Domains & Pricing Pages** | `hostinger.in`, `godaddy.com`, `bluehost.com`, `namecheap.com`, `siteground.com` | Steep promo vs. renewal anchor pricing, countdown timers, pre-selected add-on protection/email, multi-year lock-in fine print |
| **1D. Software Download Portals & Ad-Heavy Utilities** | `sourceforge.net`, `download.cnet.com`, `softpedia.com`, `filehippo.com`, `speedtest.net` | Disguised `"Download"` ad buttons, aggressive banner asymmetry, bundled installer traps, pop-under/interstitial ads |
| **1E. Fast-Fashion, D2C & Aggressive Promo Retail** | `ebay.com`, `aliexpress.com`, `nykaa.com`, `tatacliq.com`, `meesho.com` | Spin-to-win urgency popups, fake social-proof purchase toasts, crossed-out inflated MRPs, limited-time coupon timers |
| **1F. High-Pressure EdTech / Coaching & Lead-Gen** | `simplilearn.com`, `upgrad.com`, `scaler.com`, `edureka.co`, `greatlearning.in` | Aggressive callback/lead-capture popups, expiring scholarship timers, artificial seat scarcity, gated pricing behind phone/OTP |

---

### LEVEL 2 — MODERATE / Manipulation, Privacy & Friction (Lower Direct Loss)
*Expected Product Verdict: **Moderate Risk (26–65)** | Focus: Precision & Nuanced Classification*

| Class | 5–6 Target Top Websites | Primary Manipulative Patterns ("Actual") |
|---|---|---|
| **2A. Subscriptions & Hard-to-Cancel SaaS (Roach Motel)** | `adobe.com/in/creativecloud/plans.html`, `canva.com/pricing`, `dropbox.com/plans`, `grammarly.com/plans`, `linkedin.com/premium` | Annual-plan default billed upfront, auto-renewal fine print (`<11px`), asymmetric free-trial CTAs, cancellation friction cues |
| **2B. Desktop Cookie & Privacy Consent Banners** | `theguardian.com`, `bbc.com/news`, `techcrunch.com`, `reuters.com`, `cnet.com`, `forbes.com` | Asymmetric `"Accept All"` vs `"Manage / Reject"`, multi-click opt-out, pre-toggled legitimate-interest cookies |
| **2C. Email Harvesting, Newsletters & Data Collection** | `medium.com`, `quora.com`, `pinterest.com`, `slideshare.net`, `scribd.com` | Aggressive email/Google login walls, `"Sign in to continue"`, nag modals requesting email/phone for free reading |
| **2D. News Portals & Notification / Ad Nagging** | `ndtv.com`, `timesofindia.indiatimes.com`, `hindustantimes.com`, `indianexpress.com`, `moneycontrol.com` | Browser notification prompts, sticky promo banners, disguised sponsored/native articles, ad-block nag overlays |
| **2E. Freemium Apps & Upgrade Nagging** | `spotify.com/in-en/premium`, `notion.so/pricing`, `zoom.us/pricing`, `figma.com/pricing`, `slack.com/pricing` | Prominent `"Upgrade"`/`"Start Free Trial"` hierarchy vs muted free tier, recurring billing footnotes, feature-lock prompts |
| **2F. Financial Aggregators & Consent Forms** | `policybazaar.com`, `bankbazaar.com`, `paisabazaar.com`, `creditkarma.com`, `nerdwallet.com` | Pre-checked WhatsApp/SMS/email marketing toggles, `"Get Quote"` lead-gen funnels, third-party data-sharing consent |

---

### LEVEL 3 — OKAY / Clean & Genuine Control Websites (Minimal / Zero Dark Patterns)
*Expected Product Verdict: **Low Risk (0–25)** | Focus: Low False Positive Rate (FPR) & Specificity*

| Class | 5–6 Target Top Websites | Expected Behavior ("Actual") |
|---|---|---|
| **3A. Knowledge & Open Encyclopedia** | `en.wikipedia.org/wiki/Dark_pattern`, `commons.wikimedia.org`, `archive.org`, `britannica.com` *(check ads)*, `projectgutenberg.org` | Clean reading layout; zero urgency/scarcity/deception |
| **3B. Developer Documentation & Standards** | `developer.mozilla.org`, `docs.python.org`, `reactjs.org` / `react.dev`, `w3.org`, `git-scm.com` | Transparent docs, clear navigation, zero manipulation |
| **3C. Government, Public Services & Education** | `gov.in` / `india.gov.in`, `rbi.org.in`, `nasa.gov`, `who.int`, `mit.edu` | Plain official portals, honest disclosures, no sales traps |
| **3D. Open-Source & Utility Tools** | `github.com/torvalds/linux`, `gitlab.com`, `stackexchange.com` / `stackoverflow.com`, `npmjs.com`, `pypi.org` | Clean functional UI, clear controls, low/no marketing pressure |
| **3E. Clean Privacy-Respecting & Minimal Sites** | `duckduckgo.com`, `signal.org`, `mozilla.org`, `eff.org`, `proton.me` | Balanced consent/privacy UI, transparent pricing/donate options |
| **3F. Straightforward Content & Academic Libraries** | `arxiv.org`, `pubmed.ncbi.nlm.nih.gov`, `openlibrary.org`, `khanacademy.org`, `bbc.co.uk/learningenglish` | Educational/research focus, zero deceptive CTAs |

---

## 2. Step-by-Step Execution Script (`scripts/run_3_tier_eval.py`)

Build and execute an automated evaluation runner that processes **Level 1 → Level 2 → Level 3** sequentially with resume support (saves progress after every site so nothing is lost if interrupted!):

1. **Per-Site Capture & Scan:**
   - Load each URL in Playwright Chromium (`1366×900`, realistic User-Agent, `en-IN`, wait DOM settle + scroll 1–2 viewports to trigger lazy banners/modals).
   - Record: `source_type` (`LIVE` vs `BLOCKED -> DATASET_REF`), `http_status`, `host_mounted`, `shadow_highlight_count`.
   - Call `POST /api/v1/scan_multimodal` with `cloud_opt_in: false` and compressed JPEG screenshot.
   - Save **every separated metric**:
     - `page_load_ms`, `rules_ms`, `text_ms`, `ui_ms`, `opencv_ms`, `total_backend_ms`
     - `rules_count`, `text_ml_count`, `ui_gbdt_count`, `opencv_signals`, `fusion_final_count`
     - `risk_score`, `predicted_level` (`HIGH` / `MODERATE` / `OKAY`), `expected_level`
     - `level_match` (`EXACT` / `OVER_PREDICTED` / `UNDER_PREDICTED`)
     - `top_categories`, `top_3_evidence_snippets`, `rule_based_summary`
2. **Dataset Comparative Fallback (`BLOCKED -> DATASET_REF`):**
   - For any site blocked by CAPTCHA/403/login wall, select a matched real sample from `datasets/splits/test.parquet` (EC-DarkPattern), `ui_elements_test.parquet` (WIPI), or `datasets/evaluation/` matching the same category & severity level.
   - Run the exact same pipeline on it and record **Actual label vs. Product prediction** in a clearly separated `source_type = DATASET_REF` column!
3. **Checkpoint Persistence:**
   - Append every completed site immediately to `documentation/v3/tier_eval/results_raw.jsonl` so the script is 100% resumable.

---

## 3. Metrics & Comparative Analysis Required

Generate **`scripts/analyze_3_tier_eval.py`** to compute **all** of the following strictly from `results_raw.jsonl` (zero hardcoded numbers!):

1. **3×3 Severity Confusion Matrix** (`Actual: HIGH / MODERATE / OKAY` × `Predicted: HIGH / MODERATE / OKAY`):
   - Exact Tier Accuracy, ±1 Tolerance, **Severe Miss Rate** (`Actual = HIGH` predicted as `OKAY`), **False Alarm Rate** (`Actual = OKAY` predicted as `HIGH` or `MODERATE`).
2. **Binary Detection Metrics (Deceptive [HIGH+MOD] vs. Clean [OKAY]):**
   - Accuracy, Precision, Recall, F1-Score, Specificity, False Positive Rate (FPR) — reported **both** `LIVE only` and `LIVE + DATASET_REF` separately!
3. **Per-Level & Per-Class Breakdown (All 18 Classes!):**
   - Mean/median/min/max `risk_score` per level & per class.
   - Most frequently triggered dark pattern categories per class.
   - Mean `total_backend_ms` and per-component firing % (`Rules`, `Text ML`, `UI GBDT`, `OpenCV`).
4. **Actual vs. Product Error Analysis:**
   - Top 10 **False Negatives** (worst missed HIGH/MODERATE sites + exact reason why missed: DOM extraction? rule gap? threshold? bot wall?).
   - Top 10 **False Positives** (clean OKAY sites flagged too high + exact offending `evidence_text` & `rule_id`!).
5. **Risk-Score Calibration Check:**
   - Compare actual mean scores against targets (`HIGH: 66–100`, `MOD: 26–65`, `OKAY: 0–25`) and plot a clean PNG histogram/boxplot (`documentation/v3/tier_eval/risk_distribution_by_level.png`).
6. **Dataset Comparative Baseline:**
   - Compare your **live 3-tier results** side-by-side against your untouched **offline dataset splits** (EC-DarkPattern `N=4,115`, WIPI `N=26,821`) to explain real-world domain shift!

---

## 4. Required Output Deliverables (Under `documentation/v3/tier_eval/`)

1. **`THREE_TIER_EVALUATION_REPORT.md`** — complete human-readable report for your presentation & viva (Executive Summary, 3×3 Confusion Matrix, Level 1/2/3 full site-by-site **Actual vs. Product** tables, 18-class breakdown, Error Analysis, Dataset Comparison, Latency & Size Audit, Honest Limitations).
2. **`all_sites_actual_vs_product.csv`** — every single tested site (one row per URL, `LIVE` or `DATASET_REF` clearly tagged).
3. **`class_summary_metrics.csv`** — aggregated metrics for all 18 classes across the 3 levels.
4. **`component_contribution_by_level.csv`** — how Rules vs. Text ML vs. UI GBDT vs. OpenCV performed on High vs. Moderate vs. Okay.
5. **Charts (PNG via matplotlib):**
   - `confusion_matrix_3x3.png`
   - `risk_distribution_by_level.png`
   - `component_firing_by_level.png`
6. **Representative Screenshots** (`screenshots/level1_*.jpg`, `level2_*.jpg`, `level3_*.jpg`) — 2–3 best captures per level (keeps repo well under 500 MB!).

---

## 5. Final Commit Rule

- Verify repo size (`< 500 MB` excl. `.git`, `.venv`, `models/`), run `pytest -v tests/` and `node --check extension/*.js`.
- Commit cleanly on `feat/v3-multimodal-upgrade`:  
  `docs(v3): add 3-tier (high/moderate/okay) exhaustive evaluation and dataset comparison`
- **Do NOT merge to `main` without explicit user approval.**
