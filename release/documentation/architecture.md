# Ethical Eye: System Architecture Documentation

## Overview

Ethical Eye is a privacy-first browser extension and on-device AI detection system for auditing deceptive design patterns (dark patterns). The system employs a **two-tier architecture** designed to balance real-time, zero-lag web browsing with deep multimodal visual reasoning.

---

## High-Level Architecture

```text
 ┌─────────────────────────────────────────────────────────────┐
 │                    Web Browser (Chrome / Edge MV3)           │
 │                                                             │
 │   ┌──────────────────────┐        ┌─────────────────────┐   │
 │   │    Content Script    │        │   Popup / UI View   │   │
 │   │  - Visible DOM Query │        │ - Risk Gauge (0-100)│   │
 │   │  - Privacy Redaction │        │ - Findings List     │   │
 │   │  - Visual Highlights │        │ - Operating Mode    │   │
 │   │  - Evidence Tooltips │        │ - Deep Scan Trigger │   │
 │   └──────────┬───────────┘        └──────────┬──────────┘   │
 │              │ Base64 / JSON                 │ Message      │
 │              ▼                               ▼              │
 │   ┌─────────────────────────────────────────────────────┐   │
 │   │        Background Service Worker (background.js)     │   │
 │   │  - Tab Capture (Screenshot)                         │   │
 │   │  - Gateway to Localhost API (127.0.0.1:8000)        │   │
 │   └──────────────────────────┬──────────────────────────┘   │
 └──────────────────────────────┼──────────────────────────────┘
                                │ HTTP POST (REST)
                                ▼
 ┌─────────────────────────────────────────────────────────────┐
 │                 Local FastAPI Backend Service               │
 │                                                             │
 │   ┌─────────────────────────────────────────────────────┐   │
 │   │      Endpoint Router (api/v1/scan, scan_multimodal)  │   │
 │   └──────────┬───────────────────────────────┬──────────┘   │
 │              │                               │              │
 │              ▼ Fast Tier (<200ms)            ▼ Deep Tier    │
 │   ┌──────────────────────────┐    ┌─────────────────────┐   │
 │   │ Multi-Signal Fast Engine │    │  Multimodal SLM     │   │
 │   │ 1. Structural DOM Rules  │    │  (Qwen3.5-0.8B)     │   │
 │   │ 2. Word/Char Text TF-IDF │    │  - 256 Visual Patches│  │
 │   │ 3. Calibrated UI GBDT    │    │  - Bounded CPU Gen  │   │
 │   └──────────┬───────────────┘    └──────────┬──────────┘   │
 │              │                               │              │
 │              └───────────────┬───────────────┘              │
 │                              ▼                              │
 │   ┌─────────────────────────────────────────────────────┐   │
 │   │       Multi-Signal Evidence Fusion & Risk Scoring   │   │
 │   │  - Noisy-OR Cross-Signal Discount                   │   │
 │   │  - Mode Thresholding (Balanced vs High-Precision)   │   │
 │   │  - Calibrated Page Risk Score (0 - 100)             │   │
 │   └──────────────────────────┬──────────────────────────┘   │
 │                              │                              │
 │                              ▼                              │
 │   ┌─────────────────────────────────────────────────────┐   │
 │   │       Local SQLite Storage (ethical_eye.db)         │   │
 │   │  - Parameterized Scan History & Audit Logs          │   │
 │   │  - User False-Positive Feedback Log                 │   │
 │   └─────────────────────────────────────────────────────┘   │
 └─────────────────────────────────────────────────────────────┘
```

---

## 1. Tier 1: Fast Scan Pipeline (<200 ms)

Executed automatically on page load or on-demand:
1. **DOM Extraction (`content.js`)**: Traverses the visible viewport, extracting candidate interactive elements (buttons, inputs, links, modal overlays, timers). All password and financial card fields are scrubbed before serialization.
2. **Structural DOM Rules (`backend/detection/rules.py`)**: 9 compiled heuristics checking for:
   - Preselected optional checkboxes (`DP_RULE_001`)
   - Asymmetric visual weight / contrast (`DP_RULE_002`)
   - Confirmshaming decline text (`DP_RULE_003`)
   - Artificial countdown timers (`DP_RULE_004`)
   - High-pressure scarcity cues (`DP_RULE_005`)
   - Social proof badges (`DP_RULE_006`)
   - Buried cancellation instructions (`DP_RULE_007`)
   - Cancellation offboarding obstruction (`DP_RULE_008`)
   - Visual misdirection / fake download buttons (`DP_RULE_009`)
3. **Calibrated Text Classifier**: Word and character n-gram TF-IDF pipeline paired with calibrated logistic regression ($F_1 = 0.7499$).
4. **Calibrated UI Element Classifier**: Gradient Boosted Decision Trees evaluating bounding box dimensions, contrast ratios, and DOM hierarchy depth ($F_1 = 0.5103$).

---

## 2. Tier 2: Deep Multimodal SLM Pipeline (`Qwen3.5-0.8B`)

Executed on-demand when the user clicks **"Qwen Vision"**:
1. **Visual Capture**: Browser service worker calls `chrome.tabs.captureVisibleTab()` to obtain a Base64 PNG.
2. **Visual Patch Embedding**: `Qwen3VLProcessor` generates genuine 2D patch projection tokens (`pixel_values` tensor `[256, 1536]`).
3. **Bounded CPU Inference**: Autoregressive decoding is bounded by `max_new_tokens=40` with dual EOS recognition (`<|im_end|>`: 248046, `<|endoftext|>`: 248044) to prevent CPU latency stalls.
4. **Schema Enforcement & Anti-Hallucination**: Output is validated against strict Pydantic schemas. Any CSS selectors not observed in the live DOM are pruned before emitting findings.

---

## 3. Evidence Fusion & Risk Scoring

* **Evidence Fusion**: Combines signals using a calibrated Noisy-OR model with cross-signal discounts to prevent double-counting of correlated detections.
* **Operating Modes**:
  - **Balanced Mode (Default)**: Optimized for maximum recall ($F_1 = 0.9000$, 100% recall on deceptive specimens).
  - **High Precision Mode**: Strict thresholding ($T = 0.72$, Precision = 86.7%) to suppress false alarms on complex benign pages.
* **Risk Score Formulation**:
  $$\text{Score} = \min\left(100, \, \left(\sum_i \text{Weight}(\text{Sev}_i) \times \text{Conf}_i\right) \times \left(1 + 0.15 \times (\text{Categories} - 1)\right)\right)$$
  - $\le 25$: **Low Risk** (Green)
  - $26 - 65$: **Moderate Risk** (Amber)
  - $> 65$: **High Risk** (Red)

---

## 4. Privacy and Security Guardrails

* **Zero Telemetry**: All analysis runs locally on `127.0.0.1`.
* **Client-Side Form Redaction**: Sensitive attributes (`type="password"`, `autocomplete="cc-*"`, `data-private`) are purged before leaving the browser context.
* **Prompt Injection Resilience**: Webpage strings are encapsulated within `<user_page_content>` tags with strict system delimiters.

---

## 5. Multi-Tier Performance & Quantization Profile

Empirically profiled across hardware with 16 CPU cores and 16 GB RAM (`ml/benchmark_pipeline.py`):

| Pipeline Tier | Architecture / Engine | Model Disk Footprint | Mean Latency (CPU) | Throughput |
|---|---|---|---|---|
| **Tier 0** | Structural DOM & CSS Rule Engine | `< 50 KB` (Code) | **2.67 ms** | 37,465 elem/sec |
| **Tier 1A** | Classical ML Text Classifier (TF-IDF + SGD/LR) | `3.60 MB` | **9.72 ms** | 102.9 queries/sec |
| **Tier 1B** | UI-Element Geometry Classifier (GBDT) | `0.34 MB` | **11.95 ms** | 83.7 elem/sec |
| **Tier 1C** | DistilBERT Quantized INT8 Transformer | `132.97 MB` (*48.1% savings*) | **75.88 ms** | Fast deep NLP |
| **Tier 2** | Multimodal Grounded SLM (`Qwen3.5-0.8B`) | `1,687.92 MB` | On-demand (~1.8 min) | Grounded Visual SLM |

### Quantization Benefits
* **Dynamic INT8 Quantization**: Applied via PyTorch `torch.ao.quantization.quantize_dynamic` (`{Linear}, qint8`), compressing the baseline transformer from 256.1 MB down to 132.97 MB (saving 123.1 MB on disk) while maintaining full classification capabilities.
* **Resilient Grounding Recovery**: Bounded generation with regex auto-repair ensures immediate structured Pydantic compliance on consumer CPUs.
