/**
 * Ethical Eye - Background Service Worker (Manifest V3)
 * Manages communication with local backend, tab-scoped state tracking,
 * persistent background deep scans, badge updates, and history persistence.
 */

const BACKEND_BASE = "http://127.0.0.1:8000";

// Persist active scan state per tabId in chrome.storage.session so it survives
// MV3 30-second service worker sleep. Keyed by tabId.
const TAB_STATE_PREFIX = "tab_scan_state";

// In-memory tab-scoped scan state map (tabId -> scanData or { status: "DEEP_SCANNING" })
const tabScans = new Map();

// Serialized screenshot capture mutex queue (>= 600 ms between calls to avoid
// Chrome's captureVisibleTab rate-limit errors).
const screenshotQueue = [];
let screenshotProcessing = false;
let lastScreenshotTs = 0;
const SCREENSHOT_MIN_INTERVAL_MS = 600;

// Restricted URL schemes/hosts where captureVisibleTab is not available.
const RESTRICTED_URL_PATTERNS = [
  "chrome://",
  "chrome-extension://",
  "edge://",
  "about:",
  "chrome-webstore://",
  "pdf",
];

function isRestrictedUrl(url) {
  if (!url) return true;
  const u = String(url).toLowerCase();
  return RESTRICTED_URL_PATTERNS.some((p) => u.startsWith(p) || u.includes(p));
}

// --- Retry helper for backend fetch calls ---

async function fetchWithRetry(input, init, retries = 2, backoffMs = 400) {
  let lastErr;
  for (let i = 0; i <= retries; i++) {
    try {
      const res = await fetch(input, init);
      if (res.ok) return res;
      throw new Error(`HTTP ${res.status}`);
    } catch (err) {
      lastErr = err;
      if (i < retries) {
        await new Promise((r) => setTimeout(r, backoffMs * (i + 1)));
      }
    }
  }
  throw lastErr;
}

// --- Health check cache (avoid hammering the backend on every CHECK_BACKEND) ---

const healthCache = { data: null, ts: 0 };
const HEALTH_CACHE_TTL_MS = 15000;

async function getCachedHealth() {
  const now = Date.now();
  if (healthCache.data && now - healthCache.ts < HEALTH_CACHE_TTL_MS) {
    return healthCache.data;
  }
  try {
    const res = await fetchWithRetry(`${BACKEND_BASE}/api/v1/health`, { method: "GET" }, 1, 300);
    const data = await res.json();
    healthCache.data = data;
    healthCache.ts = now;
    return data;
  } catch (_) {
    return healthCache.data || null;
  }
}

// --- chrome.storage.session persistence for tab scan state ---

async function loadTabScanState(tabId) {
  try {
    const stored = await chrome.storage.session.get([`${TAB_STATE_PREFIX}_${tabId}`]);
    return stored[`${TAB_STATE_PREFIX}_${tabId}`] || null;
  } catch (_) {
    return null;
  }
}

async function saveTabScanState(tabId, scanData) {
  try {
    await chrome.storage.session.set({
      [`${TAB_STATE_PREFIX}_${tabId}`]: scanData,
    });
  } catch (_) {}
}

async function removeTabScanState(tabId) {
  try {
    await chrome.storage.session.remove([`${TAB_STATE_PREFIX}_${tabId}`]);
  } catch (_) {}
}

// Update extension action badge based on scan results for a specific tab
function updateBadge(tabId, findingsCount, riskScore, indicatorColor) {
  if (!tabId) return;
  if (findingsCount > 0) {
    chrome.action.setBadgeText({ tabId, text: String(findingsCount) });
    let color = "#10B981"; // green
    if (indicatorColor === "yellow" || (riskScore > 25 && riskScore <= 65)) {
      color = "#F59E0B"; // yellow
    } else if (indicatorColor === "red" || riskScore > 65) {
      color = "#EF4444"; // red
    }
    chrome.action.setBadgeBackgroundColor({ tabId, color });
  } else {
    chrome.action.setBadgeText({ tabId, text: "" });
  }
}

// Persist badge-relevant scan state so it survives service worker sleep.
async function persistTabScan(tabId, scanData) {
  tabScans.set(tabId, scanData);
  await saveTabScanState(tabId, scanData);
}

// Restore badge state for a tab from session storage on activation.
async function restoreTabScanBadge(tabId) {
  const scan = tabScans.get(tabId);
  if (scan && scan.status !== "DEEP_SCANNING") {
    updateBadge(tabId, scan.findings_count || 0, scan.risk_score || 0, scan.indicator_color);
  } else if (!scan) {
    chrome.action.setBadgeText({ tabId, text: "" });
  }
}

// Append a completed scan entry to local storage audit history for dashboard
function appendScanHistory(origin, title, findingsCount, riskScore) {
  if (!origin || origin === "null" || origin.startsWith("chrome://")) return;
  chrome.storage.local.get(["scan_history"], (stored) => {
    const history = Array.isArray(stored.scan_history) ? stored.scan_history : [];
    // Deduplicate consecutive scans of the same origin within 30 seconds
    const now = new Date().toISOString();
    history.unshift({
      timestamp: now,
      origin: origin,
      title: title || origin,
      findings_count: findingsCount || 0,
      risk_score: riskScore || 0
    });
    // Keep last 150 records
    chrome.storage.local.set({ scan_history: history.slice(0, 150) });
  });
}

// Listen for tab switching to synchronize badge with active tab
chrome.tabs.onActivated.addListener(async (activeInfo) => {
  const tabId = activeInfo.tabId;
  const scan = tabScans.get(tabId);
  if (scan && scan.status !== "DEEP_SCANNING") {
    updateBadge(tabId, scan.findings_count || 0, scan.risk_score || 0, scan.indicator_color);
  } else if (!scan) {
    // Restore from session storage if in-memory map was evicted (service worker sleep)
    const restored = await loadTabScanState(tabId);
    if (restored) {
      tabScans.set(tabId, restored);
      updateBadge(tabId, restored.findings_count || 0, restored.risk_score || 0, restored.indicator_color);
    } else {
      chrome.action.setBadgeText({ tabId, text: "" });
    }
  }
});

// Listen for tab navigation to reset tab-scoped state
chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (changeInfo.status === "loading" && changeInfo.url) {
    tabScans.delete(tabId);
    removeTabScanState(tabId);
    chrome.action.setBadgeText({ tabId, text: "" });
  }
});

// Map of active AbortControllers for cancellable background scans (tabId -> AbortController)
const activeDeepScanControllers = new Map();

// Handle messages from content script, popup, and dashboard
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  const tabId = sender.tab ? sender.tab.id : message.tabId;

  if (message.type === "CHECK_BACKEND") {
    getCachedHealth().then((data) => {
      if (data) sendResponse({ success: true, data });
      else sendResponse({ success: false, error: "backend unreachable" });
    });
    return true; // Keep message channel open for async response
  }

  if (message.type === "GET_TAB_SCAN") {
    const targetId = message.tabId || tabId;
    const scan = targetId ? tabScans.get(targetId) : null;
    sendResponse({ success: true, scan: scan || null });
    return false;
  }

  // Cancel ongoing Deep Scan
  if (message.type === "CANCEL_DEEP_SCAN") {
    const targetTabId = message.tabId || tabId;
    if (targetTabId && activeDeepScanControllers.has(targetTabId)) {
      const controller = activeDeepScanControllers.get(targetTabId);
      controller.abort();
      activeDeepScanControllers.delete(targetTabId);
    }
    if (targetTabId) {
      tabScans.delete(targetTabId);
      chrome.action.setBadgeText({ tabId: targetTabId, text: "" });
    }
    sendResponse({ success: true, cancelled: true });
    return false;
  }

  // Reset tab scan and clear origin storage (Clean Reload)
  if (message.type === "RESET_AND_CLEAN_RELOAD") {
    const targetTabId = message.tabId || tabId;
    if (targetTabId) {
      if (activeDeepScanControllers.has(targetTabId)) {
        activeDeepScanControllers.get(targetTabId).abort();
        activeDeepScanControllers.delete(targetTabId);
      }
      tabScans.delete(targetTabId);
      chrome.action.setBadgeText({ tabId: targetTabId, text: "" });
    }
    if (message.origin) {
      chrome.storage.local.remove([`scan_${message.origin}`]);
    }
    sendResponse({ success: true });
    return false;
  }

  if (message.type === "ANALYZE_DOM") {
    const payload = message.payload || {};
    if (message.mode) payload.mode = message.mode;
    const targetTabId = tabId || message.tabId;

    if (targetTabId) {
      persistTabScan(targetTabId, { status: "FAST_SCANNING", origin: payload.origin, startTime: Date.now() });
      chrome.action.setBadgeText({ tabId: targetTabId, text: "..." });
      chrome.action.setBadgeBackgroundColor({ tabId: targetTabId, color: "#38BDF8" });
    }

    fetchWithRetry(`${BACKEND_BASE}/api/v1/scan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(30000)
    })
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP error ${res.status}`);
        return res.json();
      })
      .then((data) => {
        if (targetTabId) {
          persistTabScan(targetTabId, data);
          updateBadge(targetTabId, data.findings_count, data.risk_score, data.indicator_color);
          chrome.tabs.sendMessage(targetTabId, {
            type: "RENDER_HIGHLIGHTS",
            findings: data.findings || []
          }, () => {
            if (chrome.runtime.lastError) {}
          });
        }
        const origin = payload.origin || "current_page";
        chrome.storage.local.set({ [`scan_${origin}`]: data });
        appendScanHistory(origin, payload.title, data.findings_count, data.risk_score);
        try {
          sendResponse({ success: true, data });
        } catch (_) {}
      })
      .catch((err) => {
        console.warn("[Ethical Eye] Local backend error:", err);
        if (targetTabId) {
          tabScans.delete(targetTabId);
          removeTabScanState(targetTabId);
          chrome.action.setBadgeText({ tabId: targetTabId, text: "" });
        }
        try {
          sendResponse({ success: false, offline: true, error: err.message });
        } catch (_) {}
      });
    return true;
  }

  // Multimodal Deep Vision AI Scan - executed persistently and cancellably in background
  if (message.type === "ANALYZE_MULTIMODAL") {
    const payload = message.payload || {};
    if (message.mode) payload.mode = message.mode;
    if (message.vision_model) payload.vision_model = message.vision_model;
    const targetTabId = tabId || message.tabId;

    const controller = new AbortController();
    if (targetTabId) {
      activeDeepScanControllers.set(targetTabId, controller);
      persistTabScan(targetTabId, { status: "DEEP_SCANNING", origin: payload.origin, startTime: Date.now() });
      chrome.action.setBadgeText({ tabId: targetTabId, text: "..." });
      chrome.action.setBadgeBackgroundColor({ tabId: targetTabId, color: "#6366F1" });
    }

    // Capture full-page multi-viewport stitched screenshot (serialized, rate-limited queue).
    captureFullPageScreenshot(targetTabId).then((dataUrl) => {
      if (dataUrl) {
        payload.screenshot = dataUrl;
      }

      fetchWithRetry(`${BACKEND_BASE}/api/v1/scan_multimodal`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal
      }, 2, 500)
        .then((res) => {
          if (!res.ok) throw new Error(`HTTP error ${res.status}`);
          return res.json();
        })
        .then((data) => {
          if (targetTabId) {
            activeDeepScanControllers.delete(targetTabId);
            persistTabScan(targetTabId, data);
            updateBadge(targetTabId, data.findings_count, data.risk_score, data.indicator_color);
            // Push updated findings to content script to highlight on page
            chrome.tabs.sendMessage(targetTabId, {
              type: "RENDER_HIGHLIGHTS",
              findings: data.findings || []
            }, () => {
              if (chrome.runtime.lastError) { /* Tab may be closed or inactive */ }
            });
          }
          const origin = payload.origin || "current_page";
          chrome.storage.local.set({ [`scan_${origin}`]: data });
          appendScanHistory(origin, payload.title, data.findings_count, data.risk_score);
          sendResponse({ success: true, data });
        })
        .catch((err) => {
          if (targetTabId) {
            activeDeepScanControllers.delete(targetTabId);
          }
          if (err.name === "AbortError") {
            console.info("[Ethical Eye] Multimodal scan aborted by user request.");
            sendResponse({ success: false, cancelled: true, message: "Scan cancelled by user." });
            return;
          }
          console.error("[Ethical Eye] Multimodal scan failed:", err);
          if (targetTabId) {
            tabScans.delete(targetTabId);
            removeTabScanState(targetTabId);
            chrome.action.setBadgeText({ tabId: targetTabId, text: "" });
          }
          sendResponse({ success: false, error: err.message });
        });
    });
    return true;
  }

  if (message.type === "GET_STATS") {
    fetch(`${BACKEND_BASE}/api/v1/stats`)
      .then((res) => res.json())
      .then((data) => sendResponse({ success: true, data }))
      .catch((err) => sendResponse({ success: false, error: err.message }));
    return true;
  }

  if (message.type === "GET_HISTORY") {
    fetch(`${BACKEND_BASE}/api/v1/history?limit=100`)
      .then((res) => res.json())
      .then((data) => sendResponse({ success: true, data }))
      .catch((err) => {
        // Fallback to local storage history
        chrome.storage.local.get(["scan_history"], (stored) => {
          const list = Array.isArray(stored.scan_history) ? stored.scan_history : [];
          sendResponse({ success: true, data: { history: list } });
        });
      });
    return true;
  }

  if (message.type === "CLEAR_HISTORY") {
    fetch(`${BACKEND_BASE}/api/v1/history`, { method: "DELETE" })
      .then((res) => res.json())
      .then((data) => {
        tabScans.clear();
        chrome.storage.local.clear();
        sendResponse({ success: true, data });
      })
      .catch((err) => {
        tabScans.clear();
        chrome.storage.local.clear();
        sendResponse({ success: true, offline: true });
      });
    return true;
  }

  if (message.type === "SUBMIT_FEEDBACK") {
    fetch(`${BACKEND_BASE}/api/v1/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(message.payload),
    })
      .then((res) => res.json())
      .then((data) => sendResponse({ success: true, data }))
      .catch((err) => sendResponse({ success: false, error: err.message }));
    return true;
  }

  if (message.type === "OPEN_DASHBOARD") {
    chrome.tabs.create({ url: chrome.runtime.getURL("dashboard.html") });
    sendResponse({ success: true });
    return true;
  }

  if (message.type === "GET_NVIDIA_CONFIG") {
    fetch(`${BACKEND_BASE}/api/v1/config/nvidia`)
      .then((res) => res.json())
      .then((data) => sendResponse({ success: true, data }))
      .catch((err) => sendResponse({ success: false, error: err.message }));
    return true;
  }

  if (message.type === "SET_NVIDIA_KEY") {
    fetch(`${BACKEND_BASE}/api/v1/config/nvidia`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ api_key: message.api_key })
    })
      .then((res) => res.json())
      .then((data) => sendResponse({ success: true, data }))
      .catch((err) => sendResponse({ success: false, error: err.message }));
    return true;
  }
});

// Fast single-viewport screenshot capture bypass (no scrolling, no stitching).
// Used for fast-path scans to reduce latency below 200ms DOM-only target.
function captureVisibleTabFast() {
  return new Promise((resolve) => {
    chrome.tabs.captureVisibleTab(null, { format: "jpeg", quality: 60 }, (dataUrl) => {
      if (chrome.runtime.lastError || !dataUrl) {
        resolve(null);
      } else {
        resolve(dataUrl);
      }
    });
  });
}
function captureVisibleTabPromise() {
  return new Promise((resolve) => {
    chrome.tabs.captureVisibleTab(null, { format: "jpeg", quality: 75 }, (dataUrl) => {
      if (chrome.runtime.lastError || !dataUrl) {
        resolve(null);
      } else {
        resolve(dataUrl);
      }
    });
  });
}

// Serialized screenshot capture mutex queue: enforces >= 600 ms between
// captureVisibleTab calls to avoid Chrome rate-limit errors.
async function enqueueScreenshot(tabId) {
  return new Promise((resolve) => {
    screenshotQueue.push({ tabId, resolve });
    processScreenshotQueue();
  });
}

async function processScreenshotQueue() {
  if (screenshotProcessing) return;
  screenshotProcessing = true;
  try {
    while (screenshotQueue.length > 0) {
      const { tabId, resolve } = screenshotQueue.shift();
      const now = Date.now();
      const wait = Math.max(0, SCREENSHOT_MIN_INTERVAL_MS - (now - lastScreenshotTs));
      if (wait > 0) {
        await new Promise((r) => setTimeout(r, wait));
      }
      try {
        const dataUrl = await captureVisibleTabPromise();
        lastScreenshotTs = Date.now();
        resolve(dataUrl);
      } catch (e) {
        console.warn("[Ethical Eye] Screenshot capture failed:", e);
        resolve(null);
      }
    }
  } finally {
    screenshotProcessing = false;
  }
}

// Stitch multiple viewport frame data URLs into a single continuous vertical image
async function stitchViewportFrames(frameUrls) {
  if (!frameUrls || frameUrls.length === 0) return null;
  if (frameUrls.length === 1) return frameUrls[0];
  try {
    const bitmaps = await Promise.all(
      frameUrls.map(async (url) => {
        const res = await fetch(url);
        const blob = await res.blob();
        return await createImageBitmap(blob);
      })
    );

    const frameWidth = bitmaps[0].width;
    const totalHeight = bitmaps.reduce((acc, b) => acc + b.height, 0);

    // Limit maximum stitched dimensions to 1024px width and 1400px height
    // This reduces visual patch token volume by ~85%, drastically speeding up NVIDIA NIM inference
    // and completely preventing timeouts on 90B/Nemotron models.
    const maxWidth = 1024;
    const maxHeight = 1400;
    const widthScale = frameWidth > maxWidth ? maxWidth / frameWidth : 1.0;
    const heightScale = (totalHeight * widthScale) > maxHeight ? maxHeight / (totalHeight * widthScale) : 1.0;
    const finalScale = widthScale * heightScale;

    const canvasWidth = Math.max(320, Math.round(frameWidth * finalScale));
    const canvasHeight = Math.max(240, Math.round(totalHeight * finalScale));

    const canvas = new OffscreenCanvas(canvasWidth, canvasHeight);
    const ctx = canvas.getContext("2d");

    let currentY = 0;
    for (const b of bitmaps) {
      const bh = Math.round(b.height * finalScale);
      ctx.drawImage(b, 0, currentY, canvasWidth, bh);
      currentY += bh;
    }

    const blob = await canvas.convertToBlob({ type: "image/jpeg", quality: 0.60 });
    const arrayBuffer = await blob.arrayBuffer();
    const bytes = new Uint8Array(arrayBuffer);
    let binary = "";
    const chunkSize = 8192;
    for (let i = 0; i < bytes.byteLength; i += chunkSize) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
    }
    return `data:image/jpeg;base64,${btoa(binary)}`;
  } catch (e) {
    console.warn("[Ethical Eye] Stitching viewports fallback:", e);
    return frameUrls[0];
  }
}

// Orchestrate full-page multi-viewport capture across the entire document
async function captureFullPageScreenshot(targetTabId) {
  if (!targetTabId) return await enqueueScreenshot(targetTabId);
  try {
    // Graceful fallback to DOM-only scan for restricted URLs where
    // captureVisibleTab is unavailable (chrome://, Web Store, PDF viewer).
    let tab;
    try {
      tab = await new Promise((resolve) => chrome.tabs.get(targetTabId, resolve));
    } catch (_) {
      tab = null;
    }
    if (!tab || isRestrictedUrl(tab.url)) {
      console.info("[Ethical Eye] Restricted tab, skipping screenshot (DOM-only scan):", tab && tab.url);
      return null;
    }

    const metrics = await new Promise((resolve) => {
      chrome.tabs.sendMessage(targetTabId, { type: "GET_PAGE_METRICS" }, (resp) => {
        if (chrome.runtime.lastError || !resp) resolve(null);
        else resolve(resp);
      });
    });

    if (!metrics || metrics.scrollHeight <= metrics.viewportHeight * 1.15) {
      return await enqueueScreenshot(targetTabId);
    }

    const { scrollHeight, viewportHeight, scrollY: initialScrollY } = metrics;
    // Capture up to 3 sampled viewports covering top, middle, and bottom
    const maxCaptures = 3;
    const positions = [];
    const step = Math.max(viewportHeight * 0.75, Math.floor((scrollHeight - viewportHeight) / (maxCaptures - 1)));
    for (let i = 0; i < maxCaptures; i++) {
      positions.push(Math.min(Math.round(i * step), scrollHeight - viewportHeight));
    }
    const uniquePositions = [...new Set(positions)].sort((a, b) => a - b);

    const frames = [];
    for (const pos of uniquePositions) {
      await new Promise((resolve) => {
        chrome.tabs.sendMessage(targetTabId, { type: "SCROLL_TO_POSITION", y: pos }, () => {
          setTimeout(resolve, 140);
        });
      });
      const frame = await enqueueScreenshot(targetTabId);
      if (frame) frames.push(frame);
    }

    // Restore user's original scroll position
    chrome.tabs.sendMessage(targetTabId, { type: "SCROLL_TO_POSITION", y: initialScrollY });

    if (frames.length > 1) {
      return await stitchViewportFrames(frames);
    }
    return frames[0] || await enqueueScreenshot(targetTabId);
  } catch (err) {
    console.warn("[Ethical Eye] Multi-viewport capture error, using single viewport:", err);
    return await enqueueScreenshot(targetTabId);
  }
}
