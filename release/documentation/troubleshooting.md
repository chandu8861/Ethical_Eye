# Ethical Eye: Troubleshooting & FAQ Guide

## Common Issues and Solutions

### 1. Extension displays "Local Rules Only" (Backend Offline)
* **Symptom**: The popup badge displays an amber dot with "Local Rules Only".
* **Cause**: The FastAPI backend is not running on `http://127.0.0.1:8000`.
* **Solution**:
  1. Open PowerShell or Command Prompt in the project directory.
  2. Start the backend:
     ```powershell
     .\start_ethical_eye.bat
     ```
  3. Verify by opening [http://127.0.0.1:8000/api/v1/health](http://127.0.0.1:8000/api/v1/health) in your browser.
  4. In the extension popup, click **Rescan**. The status badge will change to a green "Backend Online".

---

### 2. Deep Multimodal Scan ("Qwen Vision") takes several seconds on CPU
* **Symptom**: Clicking "Qwen Vision" shows "Analyzing ViT..." for 2–8 seconds before returning findings.
* **Explanation**: `Qwen3.5-0.8B` runs genuine neural Vision Transformer inference on CPU without requiring an expensive GPU.
* **Optimization**:
  - The engine bounds autoregressive generation to 40 tokens with early `<|im_end|>` termination.
  - The browser tab remains completely interactive and does not freeze during analysis.

---

### 3. Port 8000 is already in use
* **Symptom**: Starting the backend gives `[Errno 10048] error while attempting to bind on address ('127.0.0.1', 8000)`.
* **Solution**:
  Find and terminate the process using port 8000:
  ```powershell
  # Find PID using port 8000
  netstat -ano | findstr :8000
  # Stop the process (replace <PID> with the actual process ID)
  taskkill /PID <PID> /F
  ```
  Then restart with `.\start_ethical_eye.bat`.

---

### 4. Extension shows "Cannot access chrome:// or edge:// URLs"
* **Symptom**: On internal browser pages (such as `chrome://settings` or `edge://extensions`), the extension cannot highlight elements.
* **Explanation**: Browser security policies (Chrome and Edge MV3) strictly prevent extension content scripts from injecting into internal browser management URLs (`chrome://*`, `edge://*`). This is standard browser security behavior.
* **Solution**: Test Ethical Eye on regular HTTP/HTTPS websites or local test pages.

---

### 5. False Alarms on Complex E-Commerce Pages
* **Symptom**: Standard promotional banners or legitimate return policies are flagged.
* **Solution**:
  1. Open the popup and change the **Operating Mode** from **Balanced** to **High-Precision (Strict)**.
  2. Click **Rescan**. High-Precision mode raises decision thresholds ($T = 0.70$ for text, $0.85$ for UI), significantly suppressing borderline alerts (note: deterministic structural heuristics, such as pre-selected checkbox detection, still evaluate strictly).
  3. Click **Report False Positive** in the Dashboard to record feedback into local SQLite.
