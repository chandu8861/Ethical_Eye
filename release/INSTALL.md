# Ethical Eye: Installation & Setup Guide

This guide covers complete Windows installation and execution for **Ethical Eye**.

---

## 1. Prerequisites

* **Operating System**: Windows 10 or Windows 11 (x64)
* **Memory**: 16 GB Physical RAM (runs CPU-only without GPU requirements)
* **Python**: Python 3.10, 3.11, 3.12, or 3.13
* **Browser**: Google Chrome or Microsoft Edge

---

## 2. Environment Setup

### Option A: PowerShell (Recommended)
Open PowerShell in the project directory:

```powershell
# 1. Create Python virtual environment
python -m venv .venv

# 2. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-ml.txt

# 4. Download Qwen model weights (~1 GB) from HuggingFace
.\.venv\Scripts\python.exe ml\download_qwen_local.py
```

### Option B: Command Prompt (CMD)
```cmd
python -m venv .venv
.\.venv\Scripts\activate.bat
pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-ml.txt
python ml\download_qwen_local.py
```

> **Note**: The `models/` folder (~4.17 GB total) is excluded from version control to keep the repository lightweight. Models are obtained via **download** (pre-trained from HuggingFace) or **local training** (scripts in `ml/`):
>
> | Method | Applies To | Command |
> |--------|------------|---------|
> | **Download** | `qwen_local_05b/`, `qwen_vl_08b/` | `python ml/download_qwen_local.py`; load `Qwen/Qwen3-VL-0.8B` via transformers |
> | **Local Training** | `text_baseline/`, `text_optimized/`, `ui_element/`, `ui_element_optimized/`, `transformer/` | `python ml/train_text_baseline.py`, `train_ui_model.py`, `train_transformer.py` |
> | **Quantization** | `transformer/distilbert_int8/` | `python ml/quantize_models.py` |
> | **LoRA Adapters** | `qwen_lora_adapters/` | `python ml/train_qwen_lora.py` (GPU 12GB+ required) |
>
> **Graceful Degradation**: Fast tiers (DOM rules + TF-IDF + GBDT) work with locally trained models. Deep multimodal scan requires Qwen weights. Rule engine always works without weights.

---

## 3. Starting the Backend Server

### One-Click Startup
Double-click `start_ethical_eye.bat` or run in PowerShell:
```powershell
.\start_ethical_eye.bat
```

### Manual Command
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Once started, verify:
* **Health Check**: [http://127.0.0.1:8000/api/v1/health](http://127.0.0.1:8000/api/v1/health)
* **Interactive Swagger Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 4. Installing the Extension in Chrome and Edge

### Google Chrome
1. Open Google Chrome.
2. Navigate to `chrome://extensions`.
3. Enable **Developer mode** via the top-right toggle.
4. Click **Load unpacked** (top-left).
5. Select the folder:
   `release/extension` (or `extension` in the project root).
6. Click **Select Folder**. The **Ethical Eye** icon will appear in your toolbar.

### Microsoft Edge
1. Open Microsoft Edge.
2. Navigate to `edge://extensions`.
3. Enable **Developer mode** in the left sidebar menu.
4. Click **Load unpacked**.
5. Select the `release/extension` folder.
6. Click **Select Folder**.

---

## 5. Verification & Testing

Run the automated test suite to verify all 56 unit and integration tests:

```powershell
.\.venv\Scripts\pytest.exe -v
```

Run the controlled real-website evaluation suite:
```powershell
.\.venv\Scripts\python.exe ml/test_real_websites.py
```
