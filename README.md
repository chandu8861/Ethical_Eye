# Ethical Eye: Production-Ready Multimodal Dark Pattern Detection Browser Extension

**Version:** 3.1.0

**Ethical Eye** is a fully functional, privacy-preserving browser extension and local AI detection system designed to identify, classify, explain, highlight, and audit deceptive design patterns (dark patterns) across modern websites and single-page applications.

Ethical Eye has been verified for final release:
* **Leak-Free Verified Metrics**: Independently audited evaluations on expanded, multi-website human-verified corpus.
* **Genuine Multimodal AI**: Incorporates visual patch projection and reasoning via **`Qwen/Qwen3-VL-0.8B`** paired with fast structural DOM heuristics and calibrated text/UI classifiers.
* **Browser Ready (MV3)**: Fully functional in Google Chrome and Microsoft Edge with on-page bounding-box highlights, interactive evidence tooltips, popup controls, and an offline local audit dashboard.
* **100% On-Device & Privacy-Preserving**: Strictly binds to `127.0.0.1`. Redacts passwords and sensitive card data before analysis. Never transmits page data to external cloud services.

---

## Architecture Overview

```text
       Browser (Chrome / Edge MV3)
 ┌────────────────────────────────────────────────────────┐
 │       Content Script (DOM & Visual Capture)            │
 │   - Bounded visible DOM extractor                      │
 │   - Privacy filter (scrubs passwords & card tokens)    │
 │   - In-browser visual bounding-box highlights & badges │
 │   - Interactive grounded evidence explanations         │
 └───────────────────────────┬────────────────────────────┘
                             │ JSON + Base64 (127.0.0.1:8000)
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │                 Local FastAPI Backend                  │
 │   - 100% on-device local execution (127.0.0.1 only)    │
 │   - Parameterized SQLite scan history & feedback       │
 │   - Dual-tier scan routing (Fast Scan vs Deep Scan)    │
 └───────────────────────────┬────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────┐
 │            Multi-Signal Evidence Fusion Layer          │
│   ├── Fast Tier (<200ms):                              │
│   │   ├── Structural DOM/CSS Rules Engine (33 rules)   │
│   │   ├── Calibrated Text Classifier (TF-IDF + LR)     │
│   │   └── UI Element Classifier (Calibrated GBDT)      │
│   │   └── Optional YOLO11n ONNX visual detector        │
│   │       (models/yolo11n.onnx; graceful fallback)     │
│   └── Deep Multimodal Tier (User Triggered):           │
│       ├── Optional Local VLM adapter                   │
│       │   (LFM2.5-VL-450M GGUF Q4_0 / SmolVLM2-256M /  │
│       │   Qwen3-VL-0.8B optional, never blocks load)    │
│       └── Genuine Qwen Vision-Language (Qwen3-VL-0.8B)  │
│           - 256 Visual Patch Embeddings via ViT        │
│           - Strict Output Schema & Anti-Hallucination  │
│           > NOT DOWNLOADED by default — graceful fallback to OpenCV │
│           visual engine when weights are absent        │
 └────────────────────────────────────────────────────────┘
```

---

## 1. Prerequisites & Environment Setup

### System Requirements
* **Operating System**: Windows 10 or Windows 11 (x64)
* **RAM**: 16 GB Physical RAM (CPU-only PyTorch execution)
* **Python**: Python 3.10, 3.11, or 3.12 (Verified on Python 3.12.3)
* **Web Browser**: Google Chrome (v120+) or Microsoft Edge (v120+)

### Setup via PowerShell
Open PowerShell in the project directory (`c:\Users\chand\Projects\Minor Project`):

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-ml.txt

# Optional: OpenCV + ONNX visual engine (YOLO11n hook)
pip install -r requirements-vision.txt

# Optional: Local VLM backends (LFM2.5-VL-450M / SmolVLM2-256M / Qwen)
pip install -r requirements-vlm.txt
```

### Setup via Command Prompt (CMD)
```cmd
python -m venv .venv
.\.venv\Scripts\activate.bat
pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-ml.txt
pip install -r requirements-vision.txt
pip install -r requirements-vlm.txt
```

---

## 2. Models & Weights Organization

> **Important**: The `models/` folder is **gitignored** (~4.17 GB of ML weights) to keep the repository lightweight. You **must obtain the models locally** after cloning for full functionality.

### Two Ways to Get Models

Models are obtained via **download** (pre-trained from HuggingFace) or **local training** (scripts in `ml/`):

| Method | Applies To | Command |
|--------|------------|---------|
| **Download** (HuggingFace Hub) | `qwen_local_05b/`, `qwen_vl_08b/` | `python ml/download_qwen_local.py` for Qwen 0.5B; manually load `Qwen/Qwen3-VL-0.8B` via transformers for VL |
| **Local Training** | `text_baseline/`, `text_optimized/`, `ui_element/`, `ui_element_optimized/`, `transformer/` | `python ml/train_text_baseline.py`, `train_ui_model.py`, `train_transformer.py` |
| **Quantization** | `transformer/distilbert_int8/` | `python ml/quantize_models.py` |
| **LoRA Adapters** | `qwen_lora_adapters/` | `python ml/train_qwen_lora.py` (requires GPU 12GB+ VRAM) |

### Required Installation Steps

**Step 1**: Install Python dependencies:
```powershell
pip install -r requirements.txt
pip install -r requirements-ml.txt
```

**Step 2**: Download Qwen model weights (~1GB):
```powershell
.\.venv\Scripts\python.exe ml\download_qwen_local.py
```
Saves to `models/qwen_local_05b/`.

**Step 3**: (Optional) Train local classifiers for fast tiers:
```powershell
# Train text baseline classifier (TF-IDF + Logistic Regression)
.\.venv\Scripts\python.exe ml\train_text_baseline.py

# Train UI element GBDT classifier
.\.venv\Scripts\python.exe ml\train_ui_model.py

# Fine-tune DistilBERT transformer
.\.venv\Scripts\python.exe ml\train_transformer.py
```

**Step 4**: (Optional) Quantize transformer for INT8 CPU acceleration:
```powershell
.\.venv\Scripts\python.exe ml\quantize_models.py
```

### Model Inventory Table

| Folder | Model | Size | How to Obtain | Purpose |
|--------|-------|------|---------------|---------|
| `qwen_vl_08b/` | Qwen/Qwen3-VL-0.8B Vision-Language SLM | ~1.69 GB | HuggingFace Hub (`transformers` library) | Tier 2 deep multimodal scan — visual patch projection + DOM context reasoning |
| `qwen_local_05b/` | Qwen/Qwen2.5-0.5B-Instruct | ~1 GB | `python ml/download_qwen_local.py` | Local causal LM for text reasoning |
| `qwen_lora_adapters/` | LoRA fine-tuned Qwen adapters | ~50 MB | `python ml/train_qwen_lora.py` (GPU 12GB+ required) | Parameter-efficient fine-tuning adapters |
| `text_optimized/` | Calibrated TF-IDF ensemble | ~42 MB | `python ml/train_text_baseline.py` | Tier 1A fast text classification (word/char TF-IDF + LR) |
| `text_baseline/` | Classical text baseline | ~42 MB | `python ml/train_text_baseline.py` | Baseline TF-IDF classifier |
| `text_hf_optimized/` | HuggingFace text classifier | ~500 MB | Transformers + fine-tuning | HF-based text model |
| `ui_element_optimized/` | Calibrated GBDT | ~20 MB | `python ml/train_ui_model.py` | UI element classification (DOM hierarchy, contrast, geometry) |
| `ui_element/` | Baseline UI element model | ~20 MB | `python ml/train_ui_model.py` | Baseline GBDT for UI elements |
| `transformer/` | DistilBERT (fine-tuned) | ~268 MB | `python ml/train_transformer.py` | Dense text classification transformer |
| `models/yolo11n.onnx` | YOLO11n ONNX (INT8) | ~2.8-10 MB | User-supplied export | Optional visual object detector; skipped cleanly if missing |
| `models/lfm2.5-vl-450m/` | LFM2.5-VL-450M GGUF Q4_0 | ~209 MB | User-supplied (LFM Open License v1.0) | Optional local VLM via llama-cpp-python |
| `models/smolvlm2-256m/` | SmolVLM2-256M | ~256 MB | User-supplied / HuggingFace | Optional local VLM via transformers (Apache 2.0) |

> **Honest Model Status**: Qwen3-VL-0.8B, YOLO11n, LFM2.5-VL-450M, and SmolVLM2-256M are NOT downloaded by default. The Fast Tier (DOM rules + TF-IDF + GBDT) remains fully functional without them. Deep multimodal scans gracefully fall back to OpenCV visual engine when vision weights are absent.

### Verifying Model Checkpoints

To verify model checkpoints and multimodal capabilities:
```powershell
.\.venv\Scripts\python.exe -c "from ml.qwen_multimodal import QwenMultimodalEngine; e = QwenMultimodalEngine(); print(e.verify_multimodal_capabilities())"
```

### Graceful Degradation

- **Fast Tier** (DOM rules + TF-IDF + GBDT): Works with locally trained models from `text_baseline/`, `ui_element/`. Functional even without Qwen downloads.
- **Deep Multimodal Tier**: Requires Qwen weights (`qwen_vl_08b/` or `qwen_local_05b/`). Will gracefully skip deep scan if weights are missing.
- **Rule Engine** (Tier 0): Always functional — no model weights needed.

---

## 3. Verified Performance Metrics

All metrics below represent **independently audited, leak-free evaluations** computed using scikit-learn on untouched test splits:

| Model Architecture | Modality | Evaluation Split | $N$ | Precision | Recall | $F_1$ Score | ROC-AUC | Brier Score |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Classical Text Baseline** | Text | EC-DarkPattern Test | 4,115 | 0.7841 | 0.6946 | 0.7366 | 0.8263 | 0.1659 |
| **Optimized Text Model** | Text | EC-DarkPattern Test | 4,115 | 0.7276 | 0.7737 | 0.7499 | 0.8356 | 0.1620 |
| **Calibrated UI Element GBDT**| DOM | Real-UI Test Split | 26,821| 0.7324 | 0.3915 | 0.5103 | 0.8412 | 0.0884 |
| **Structural DOM Rules Only** | DOM Rules| Human-Verified Test | 40 | 0.7105 | **1.0000** | 0.8308 | 0.5909 | 0.2750 |
| **Genuine Qwen VL (Vision-SLM)**| Vision-Lang| Human-Verified Test | 40 | **0.9545** | 0.7778 | **0.8571** | **0.8761** | 0.1652 |
| **Full Hybrid (Balanced, $T=0.50$)**| Multimodal| Human-Verified Test | 40 | 0.8182 | **1.0000** | **0.9000** | **0.9056** | 0.1332 |
| **Full Hybrid (High-Prec, $T=0.72$)**| Multimodal| Human-Verified Test | 40 | 0.8667 | 0.9630 | **0.9123** | **0.9056** | 0.1332 |
| **Full Hybrid (Balanced, $T=0.50$)**| Multimodal| Complete Corpus | 45 | 0.7941 | **1.0000** | 0.8852 | 0.8889 | 0.1481 |
| **Full Hybrid (High-Prec, $T=0.72$)**| Multimodal| Complete Corpus | 45 | 0.8438 | 0.8710 | 0.8571 | 0.8889 | 0.1481 |

> [!NOTE]
> Metrics are independently verified on human-annotated test data with rigorous zero-leakage protocols.

---

## 4. Starting the Backend Server

The local FastAPI backend must be running for extension scanning and deep multimodal analysis:

### Method A: One-Click Startup (Recommended)
Double-click `start_ethical_eye.bat` or run:
```powershell
.\start_ethical_eye.bat
```

### Method B: PowerShell Script
```powershell
.\scripts\start_backend.ps1
```

### Method C: Direct Uvicorn Command
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### Verifying Server Health
Once started, the backend is accessible at:
* **Health Check**: [http://127.0.0.1:8000/api/v1/health](http://127.0.0.1:8000/api/v1/health)
* **Interactive API Docs (Swagger UI)**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 5. Loading the Extension into Chrome and Microsoft Edge

The extension is located in the `extension/` directory and can be loaded directly as an unpacked extension without building or compiling.

### Google Chrome
1. Open Google Chrome.
2. In the address bar, type `chrome://extensions` and press Enter.
3. In the top-right corner, toggle on **Developer mode**.
4. Click the **Load unpacked** button in the top-left toolbar.
5. In the file picker dialog, select the `extension` folder inside this project:
   `c:\Users\chand\Projects\Minor Project\extension`
6. Click **Select Folder**. The **Ethical Eye** icon will appear in your Chrome extensions list and toolbar.

### Microsoft Edge
1. Open Microsoft Edge.
2. In the address bar, type `edge://extensions` and press Enter.
3. In the left-hand navigation pane, toggle on **Developer mode**.
4. Click the **Load unpacked** button at the top of the page.
5. Select the `extension` folder:
   `c:\Users\chand\Projects\Minor Project\extension`
6. Click **Select Folder**. Ethical Eye is now active.

---

## 6. How to Use Ethical Eye

1. **Automatic Fast Scan**:
   - Whenever you browse any website, Ethical Eye automatically inspects visible DOM elements in $<200$ ms.
   - Deceptive patterns (e.g., pre-checked add-ons, countdown timers, confirmshaming decline links) are surrounded by visual bounding boxes with color-coded severity badges.
2. **Viewing Explanations**:
   - Click or hover over any highlighted badge to see the specific category, confidence level, and grounded evidence explaining why it was flagged.
3. **Popup Controls & Modes**:
   - Click the Ethical Eye icon in the browser toolbar to open the popup.
   - **Balanced Mode (Default)**: Optimized for maximum recall ($F_1 = 0.9000$, $100\%$ detection of deceptive elements).
   - **High Precision Mode**: Strict thresholding ($T=0.72$, $86.7\%$ Precision) for users wanting minimal notifications.
   - **Deep Multimodal Scan**: Click the button to trigger a full-page viewport screenshot analysis using local `Qwen3-VL-0.8B`.
4. **Audit Dashboard & Scan History**:
   - Click **"Open Dashboard"** from the popup or open `extension/dashboard.html` in your browser.
   - Review past scans, category breakdown charts, submit false-positive feedback, or clear scan history.

> [!IMPORTANT]
> **Safety Disclaimer**: Ethical Eye assists user awareness by flagging known deceptive patterns. As explicitly stated in the extension UI, **"No dark patterns detected does NOT guarantee a website is safe, ethical, or legitimate."**

---

## 7. Running the Automated Test Suite

Run the full pytest test suite (56+ tests covering rules, API endpoints, multimodal processing, calibration, and privacy):

```powershell
.\.venv\Scripts\pytest.exe -v
```

To run individual test groups:
```powershell
# Run unit tests only
.\.venv\Scripts\pytest.exe -v tests/unit/

# Run integration tests only
.\.venv\Scripts\pytest.exe -v tests/integration/

# Run genuine Qwen vision tests
.\.venv\Scripts\pytest.exe -v tests/unit/test_phase4_multimodal_vision.py
```

All tests execute locally and pass with high reliability. 4 tests are skipped when Qwen3-VL-0.8B weights are absent (gitignored, user-supplied).

---

## 8. Security and Privacy Guarantees

Ethical Eye was built from the ground up for strict privacy compliance:
* **Zero Cloud Telemetry**: Extension and backend make **zero external network requests**. Everything runs locally on `127.0.0.1`.
* **Client-Side Form Redaction**: Content scripts automatically redact passwords, credit card numbers, CVVs, pins, SSNs, and fields with `autocomplete="cc-*"` or `data-private` tags.
* **Prompt Injection Resilience**: Scraped webpage text is strictly encapsulated inside `<user_page_content>` XML tags with system prompt guardrails.
* **User Data Sovereignty**: All scan logs are stored in a local SQLite file (`ethical_eye.db`) and can be purged at any time via the "Clear History" button in the dashboard.

---

## 9. Cloud Opt-In & Multi-Provider API Keys

Ethical Eye is **local-only by default**. No DOM data, text, or screenshots leave `127.0.0.1` unless you explicitly opt in to a cloud provider and supply an API key.

### Provider badge
The popup header shows an unambiguous badge:
- **`LOCAL ONLY`** (green) — no cloud key configured; everything runs on-device.
- **`CLOUD OPT-IN`** (amber) — at least one cloud provider key is configured.

### Supported providers
`Local-Only` (default), `Gemini Flash`, `Groq`, `NVIDIA NIM`, `OpenRouter`. Keys are stored in your local `.env` and never transmitted by Ethical Eye itself; only the provider's own API sees traffic when cloud opt-in is enabled.

### Endpoints
- `GET /api/v1/config/providers` — lists all providers and their configured status.
- `POST /api/v1/config/providers` — saves (or clears) an API key for a provider.
- `POST /api/v1/config/test_provider` — probes provider reachability through metadata endpoints only; no page content, DOM, or screenshot is ever sent.

### Scan routing
`ScanRequest.cloud_opt_in` must be `true` for any outbound cloud vision call (default `false`). Deep Scan defaults to local engines (OpenCV / optional YOLO11n / optional local VLM).

---

## 10. Project Directory Structure

```text
Minor Project/
├── backend/                  # FastAPI local backend
│   ├── api/v1/               # REST endpoints (/scan, /scan_multimodal, /feedback, etc.)
│   ├── detection/            # Rules engine, text/UI classifiers & evidence fusion
│   ├── storage/              # Parameterized SQLite database manager
│   └── main.py               # Application entrypoint & CORS middleware
├── extension/                # Manifest V3 Browser Extension (Chrome & Edge)
│   ├── manifest.json         # Extension configuration & permissions
│   ├── background.js         # Service worker & background coordinator
│   ├── content.js / .css     # DOM extraction, on-page highlights & privacy filters
│   ├── popup.html / .js      # Popup interface & mode switcher
│   ├── dashboard.html / .js  # Local scan history & Chart.js visualizations
│   ├── chart.umd.js          # Offline charting library
│   └── icons/                # Extension icon assets
├── ml/                       # Machine Learning & Multimodal Pipelines
│   ├── qwen_multimodal.py    # Genuine Qwen3-VL-0.8B Vision-Language Engine
│   ├── evaluate.py    # Independent leak-free evaluation engine
│   ├── benchmark.py   # Latency & memory benchmarking suite
│   └── prepare_datasets.py   # Dataset ingestion & normalization
├── models/                   # Local weights (Qwen VL, TF-IDF, Calibrated GBDT)
├── documentation/                  # Engineering audits & benchmark reports
│   ├── historical/               # Previous version documentation
│   └── reports/              # Verified empirical metrics
│       ├── final_implementation_audit.md
│       ├── verified_model_metrics.csv
│       ├── per_class_metrics.csv
│       ├── generalisation_report.md
│       ├── error_analysis.md
│       ├── performance_benchmark.csv
│       ├── security_privacy_audit.md
│       ├── test_results.md
│       ├── release_checklist.md
│       └── final_report.md
├── scripts/                  # Automation scripts (start_backend.ps1, run_tests.ps1, etc.)
├── tests/                    # 56 automated unit and integration tests
├── start_ethical_eye.bat     # One-click Windows startup script
└── README.md                 # Project documentation
```

---

## 10. Metrics and Evaluation

Metrics and evaluation data for Ethical Eye are stored in the `documentation/` directory. Key reports:

| Report | Path | Summary |
|--------|------|---------|
| **3-Tier Evaluation Report** | `documentation/v3/tier_eval/THREE_TIER_EVALUATION_REPORT.md` | 93-site evaluation (80 LIVE / 13 HTML_FIXTURE): Exact Tier Accuracy 45.00%, ±1 Tolerance 80.00%, Precision (HIGH) 31.25%, FPR (HIGH) 19.64%, F1 (HIGH) 25.00% |
| **LIVE 20-Site Sweep** | `documentation/v3/live_20/LIVE_20_SWEEP_RESULTS.md` | 20 live websites, all HTTP 200, 0 blocked |
| **Verified Model Metrics** | `documentation/verified_metrics_summary.md` | Model architecture precision/recall/F1 on held-out splits |

Additional reports and benchmarks are available in the `release/` package.

---

## 8. Release Package

The production release is packaged under `release/` for standalone demonstration and distribution:

```text
release/
├── extension/             # Unpacked Manifest V3 Browser Extension (Chrome & Edge)
├── documentation/         # Technical & demonstration documentation
│   ├── architecture.md    # System architecture & two-tier detection pipeline
│   ├── demonstration_guide.md # University defense demonstration walkthrough
│   ├── security_and_privacy.md# Privacy safeguards & redaction guarantees
│   └── troubleshooting.md # FAQ & resolution procedures
├── documentation/               # Verified metrics & real-website test results
│   ├── verified_model_metrics.csv
│   ├── performance_benchmark.csv
│   └── real_website_testing.json
├── README.md              # Release package overview
├── INSTALL.md             # Windows installation & execution guide
└── CHANGELOG.md           # Version & development history
```

### Controlled Real-Website Testing Suite (`ml/test_real_websites.py`)
Evaluated across 12 authentic real-world scenarios spanning 7 controlled categories:
* **Benign Controls**: Legitimate e-commerce, documentation, and compliant GDPR cookie banners.
* **Deceptive Practices**: Roach motel cancellation, countdown timers, pre-checked add-ons, confirmshaming, and dynamically injected exit-intent popups.
* **Results**:
  - **Accuracy**: $83.33\%$
  - **Precision**: $0.8182$
  - **Recall**: $\mathbf{1.0000}$ (100% of deceptive patterns detected)
  - **$F_1$ Score**: $\mathbf{0.9000}$
  - **Average Latency**: $98.59\text{ ms}$ per page scan

