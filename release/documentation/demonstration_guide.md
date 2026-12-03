# Ethical Eye: Live Project Demonstration Guide

This guide provides step-by-step instructions for demonstrating **Ethical Eye** during an academic presentation or live defense.

---

## Pre-Demonstration Setup Checklist

1. **Verify Backend is Running**:
   ```powershell
   .\start_ethical_eye.bat
   ```
   Open [http://127.0.0.1:8000/api/v1/health](http://127.0.0.1:8000/api/v1/health) in your browser. Confirm that `"status": "healthy"` and `"models_loaded": true`.

2. **Load Extension in Google Chrome or Microsoft Edge**:
   - Navigate to `chrome://extensions` or `edge://extensions`.
   - Enable **Developer mode**.
   - Click **Load unpacked** and select:
     `c:\Users\chand\Projects\Minor Project\release\extension`
   - Pin the **Ethical Eye** icon to your toolbar.

---

## Recommended Demonstration Flow

### Scene 1: Real-Time Fast Scan & On-Page Highlighting
* **Objective**: Show that Ethical Eye automatically detects deceptive elements in $<200$ ms without noticeable lag.
* **Demonstration Steps**:
  1. Open a test e-commerce page (or use the included test fixture in `datasets/evaluation/`).
  2. Observe the automatic detection:
     - Deceptive elements (e.g. countdown timers, pre-checked add-ons) are highlighted with visual bounding boxes.
     - Severity badges (Low, Medium, High) appear directly next to the flagged controls.
  3. Hover over or click on any highlighted badge to reveal the **Evidence Tooltip**:
     - Point out the grounded explanation citing the exact text or visual attribute.
     - Point out the confidence score and pattern category.

### Scene 2: Popup Controls & Risk Scoring
* **Objective**: Show the interactive risk gauge, category breakdown, and operating modes.
* **Demonstration Steps**:
  1. Click the **Ethical Eye** icon in the toolbar.
  2. Show the **Risk Gauge**:
     - Point out the numerical score ($0\text{--}100$) and color code (Green, Amber, Red).
     - Point out the detection summary and the safety notice:
       > *"No dark patterns detected does NOT guarantee a website is safe, ethical, or legitimate."*
  3. Switch **Operating Mode**:
     - Toggle between **Balanced Mode** (default, higher recall) and **High-Precision Mode** (stricter threshold, minimizes false alarms).
     - Click **Rescan** to demonstrate dynamic threshold adaptation.

### Scene 3: Deep Multimodal AI Scan (`Qwen3.5-0.8B`)
* **Objective**: Demonstrate genuine Vision-Language AI analyzing visual hierarchy and screenshots.
* **Demonstration Steps**:
  1. In the popup, click **"Qwen Vision"**.
  2. Show the non-blocking progress state:
     - The button animates to `"Analyzing ViT..."`.
     - The browser tab remains fully interactive and responsive (zero freezing).
  3. Explain the underlying ML workflow:
     - Viewport screenshot is captured and converted into 256 2D visual patch tokens.
     - `Qwen3.5-0.8B` correlates visual contrast with text semantics.
     - Results are fused back into the report with anti-hallucination selector verification.

### Scene 4: Local Analytics Dashboard & Privacy Controls
* **Objective**: Demonstrate local audit history, visualizations, and user privacy sovereignty.
* **Demonstration Steps**:
  1. In the popup, click **Dashboard** (or open `release/extension/dashboard.html`).
  2. Review the **Visual Statistics**:
     - Category distribution chart (rendered completely offline via bundled `chart.umd.js`).
     - Scan history log detailing recent audits, timestamps, and severity levels.
  3. Demonstrate **False-Positive Feedback**:
     - Click "Report False Positive" to show how user feedback is logged into local SQLite.
  4. Demonstrate **Privacy Sovereignty**:
     - Click **"Clear History"** and confirm. Show that all local audit records are permanently wiped.

---

## Key Talking Points for Evaluators

1. **Why Two Tiers?**
   - Running deep neural networks on every scroll blocks browser execution. The fast tier ($<200$ ms) handles 95% of routine inspection using DOM rules and calibrated classical models; the deep multimodal SLM is invoked on-demand for complex layouts.
2. **Authentic, Leak-Free Metrics**:
   - Emphasize that metrics were independently audited and calculated on human-verified, website-separated test data ($F_1 = 0.9000$ in Balanced Mode, $F_1 = 0.9123$ in High-Precision Mode).
3. **100% Privacy by Design**:
   - Zero telemetry. Passwords and credit cards are scrubbed client-side before analysis. Backend binds strictly to `127.0.0.1`.
