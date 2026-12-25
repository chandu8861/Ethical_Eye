# Ethical Eye: Production-Ready Dark Pattern Detector (Release Package)

**Ethical Eye** is a privacy-preserving browser extension and on-device AI detection system designed to identify, classify, explain, and audit deceptive design patterns (dark patterns) on modern websites.

**Version:** 3.0.0

---

## Release Highlights

* **Two-Tier Architecture**:
  - **Fast Scan Tier (<200 ms)**: Real-time DOM rules and calibrated classical machine learning models.
  - **Deep Scan Tier**: User-triggered multimodal Vision-Language analysis powered by `Qwen/Qwen3-VL-0.8B` (graceful OpenCV fallback when weights absent).
* **Browser Ready (MV3)**: Fully functional in Google Chrome and Microsoft Edge without requiring developer tools.
* **100% On-Device & Zero Telemetry**: Binds strictly to `127.0.0.1`. Automatically redacts passwords and financial data.
* **Leak-Free Verified Metrics**: Validated on human-annotated multi-website evaluation data ($F_1 = 0.9000$ in Balanced Mode; Precision = 86.7% in High-Precision Mode).

---

## Release Directory Structure

```text
release/
├── extension/             # Unpacked Manifest V3 Browser Extension (Chrome & Edge)
│   ├── manifest.json      # Extension configuration
│   ├── popup.html / .js   # Popup interface & controls
│   ├── dashboard.html/.js # Audit history & charts
│   ├── content.js / .css  # DOM extraction & highlights
│   └── background.js      # Service worker gateway
├── documentation/         # Technical documentation
│   ├── architecture.md    # System design & two-tier pipeline
│   ├── demonstration_guide.md # University defense walkthrough
│   ├── security_and_privacy.md# Privacy guarantees & redaction
│   └── troubleshooting.md # FAQ & resolution steps
├── reports/               # Verified empirical metrics
│   ├── verified_model_metrics.csv
│   ├── performance_benchmark.csv
│   └── real_website_testing.json
├── README.md              # Package overview
├── INSTALL.md             # Installation and setup instructions
└── CHANGELOG.md           # Version and development history
```

---

## Quickstart

### 1. Launch the Local Backend
From the project root:
```powershell
.\start_ethical_eye.bat
```
Verify the server at [http://127.0.0.1:8000/api/v1/health](http://127.0.0.1:8000/api/v1/health).

### 2. Load the Extension
1. Open Chrome (`chrome://extensions`) or Edge (`edge://extensions`).
2. Toggle on **Developer mode**.
3. Click **Load unpacked** and select the `release/extension` folder.
4. Browse any webpage and view real-time dark pattern highlights!

For detailed setup instructions, see [INSTALL.md](INSTALL.md).
