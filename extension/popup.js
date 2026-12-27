// @ts-nocheck
/**
 * Ethical Eye - Extension Popup Controller
 * Manages scan summaries, risk gauge visualization, operating modes,
 * on-page highlight controls, tab-scoped state tracking, live timer telemetry,
 * and background Qwen deep scans.
 */

(function () {
  "use strict";

  // --- DOM Element References ---
  let backendBadge = null;
  let backendText = null;
  let siteDomain = null;
  let riskScoreEl = null;
  let riskLevelEl = null;
  let riskSummaryEl = null;
  let gaugeFill = null;
  let findingsCountEl = null;
  let categoriesCountEl = null;
  let confidenceValEl = null;
  let categoryPills = null;
  let categoriesSection = null;
  let findingsList = null;
  let toggleHighlights = null;
  let operatingModeSelect = null;
  let btnRescan = null;
  let scanBtnIcon = null;
  let scanBtnText = null;
  let btnMultimodalScan = null;
  let multimodalBtnIcon = null;
  let multimodalBtnText = null;
  let btnDashboard = null;
  let btnCleanReload = null;
  let executiveSummarySection = null;
  let executiveSummaryText = null;
  let timingScanEl = null;
  let timingAiEl = null;

  // --- Deep Scan Model & Cloud Vision API Key Elements ---
  let deepScanModelSelect = null;
  let btnConfigKey = null;
  let apiKeyModal = null;
  let btnCloseApiModal = null;
  let inputNvidiaKey = null;
  let btnSaveNvidiaKey = null;
  let apiStatusBadge = null;
  let apiStatusDot = null;
  let apiStatusText = null;
  let selectKeyProvider = null;
  let keySaveFeedback = null;

  const MODEL_LABELS = {
    "nvidia_llama_11b": "⚡ Llama 3.2 11B",
    "openrouter_gemma_26b": "🌟 Gemma 4 26B",
    "nvidia_nemotron_30b": "🧠 Nemotron 30B",
    "local_qwen": "💻 Local Qwen"
  };

  // --- Pipeline Stage Tab Elements ---
  let stageTabsContainer = null;
  let tabAll = null;
  let tabStage1 = null;
  let tabStage2 = null;
  let tabStage3 = null;
  let tabCountAll = null;
  let tabCountStage1 = null;
  let tabCountStage2 = null;
  let tabCountStage3 = null;
  let stageInfoBanner = null;
  let stageBannerDesc = null;
  let stageBannerModel = null;

  // --- Runtime State ---
  let activeTabId = null;
  let activeOrigin = "";
  let isFastScanning = false;
  let isDeepScanning = false;
  let fastScanTimer = null;
  let fastScanStartTime = 0;
  let deepScanTimer = null;
  let deepScanStartTime = 0;
  let currentScanFindings = [];
  let currentScanStages = null;
  let activeStageTab = "all";
  let activeCategoryFilter = null;
  let activeSeverityFilter = "all";
  let severityFilterBar = null;

  /**
   * Initialize DOM references and attach listeners once loaded.
   */
  document.addEventListener("DOMContentLoaded", () => {
    initElements();
    initTabContext();
    checkBackendConnectivity();
    bindEventListeners();
  });

  /**
   * Cache all necessary DOM elements.
   */
  function initElements() {
    backendBadge = document.getElementById("backend-status");
    backendText = document.getElementById("backend-text");
    siteDomain = document.getElementById("site-domain");
    riskScoreEl = document.getElementById("risk-score");
    riskLevelEl = document.getElementById("risk-level-badge");
    riskSummaryEl = document.getElementById("risk-summary");
    gaugeFill = document.getElementById("gauge-fill");
    findingsCountEl = document.getElementById("findings-count");
    categoriesCountEl = document.getElementById("categories-count");
    confidenceValEl = document.getElementById("confidence-val");
    categoryPills = document.getElementById("category-pills");
    categoriesSection = document.getElementById("categories-section");
    findingsList = document.getElementById("findings-list");
    toggleHighlights = document.getElementById("toggle-highlights");
    operatingModeSelect = document.getElementById("operating-mode");
    btnRescan = document.getElementById("btn-rescan");
    scanBtnIcon = document.getElementById("scan-btn-icon");
    scanBtnText = document.getElementById("scan-btn-text");
    btnMultimodalScan = document.getElementById("btn-multimodal-scan");
    multimodalBtnIcon = document.getElementById("multimodal-btn-icon");
    multimodalBtnText = document.getElementById("multimodal-btn-text");
    btnDashboard = document.getElementById("btn-dashboard");
    btnCleanReload = document.getElementById("btn-clean-reload");
    executiveSummarySection = document.getElementById("executive-summary-section");
    executiveSummaryText = document.getElementById("executive-summary-text");
    timingScanEl = document.getElementById("timing-scan");
    timingAiEl = document.getElementById("timing-ai");

    deepScanModelSelect = document.getElementById("deep-scan-model");
    btnConfigKey = document.getElementById("btn-config-key");
    apiKeyModal = document.getElementById("api-key-modal");
    btnCloseApiModal = document.getElementById("btn-close-api-modal");
    inputNvidiaKey = document.getElementById("input-nvidia-key");
    btnSaveNvidiaKey = document.getElementById("btn-save-nvidia-key");
    apiStatusBadge = document.getElementById("api-status-badge");
    apiStatusDot = document.getElementById("api-status-dot");
    apiStatusText = document.getElementById("api-status-text");
    selectKeyProvider = document.getElementById("select-key-provider");
    keySaveFeedback = document.getElementById("key-save-feedback");

    stageTabsContainer = document.getElementById("stage-tabs-container");
    tabAll = document.getElementById("tab-all");
    tabStage1 = document.getElementById("tab-stage1");
    tabStage2 = document.getElementById("tab-stage2");
    tabStage3 = document.getElementById("tab-stage3");
    tabCountAll = document.getElementById("tab-count-all");
    tabCountStage1 = document.getElementById("tab-count-stage1");
    tabCountStage2 = document.getElementById("tab-count-stage2");
    tabCountStage3 = document.getElementById("tab-count-stage3");
    stageInfoBanner = document.getElementById("stage-info-banner");
    stageBannerDesc = document.getElementById("stage-banner-desc");
    stageBannerModel = document.getElementById("stage-banner-model");
    severityFilterBar = document.getElementById("severity-filter-bar");
  }

  /**
   * Determine current active browser tab and origin.
   */
  function initTabContext() {
    if (!chrome?.tabs?.query) {
      if (siteDomain) siteDomain.textContent = "Browser Extension View";
      return;
    }

    chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
      if (tabs && tabs[0]) {
        const tab = tabs[0];
        activeTabId = tab.id;

        try {
          if (tab.url) {
            const urlObj = new URL(tab.url);
            activeOrigin = urlObj.origin;
            if (siteDomain) {
              siteDomain.textContent = urlObj.hostname || "Current Tab";
            }
          } else {
            if (siteDomain) siteDomain.textContent = "System Tab";
          }
        } catch {
          if (siteDomain) siteDomain.textContent = "Local Page";
        }

        loadOperatingMode();
        loadScanData();
      }
    });
  }

  /**
   * Query backend health status via service worker with fast local fallback.
   */
  function checkBackendConnectivity() {
    if (!chrome?.runtime?.sendMessage) return;

    chrome.runtime.sendMessage({ type: "CHECK_BACKEND" }, (response) => {
      if (!backendBadge || !backendText) return;

      if (response && response.success && response.data) {
        backendBadge.className = "backend-badge status-online";
        backendText.textContent = "Backend Online";
      } else {
        backendBadge.className = "backend-badge status-offline";
        backendText.textContent = "Local Rules Only";
      }
    });

    // Defensive fallback: if background doesn't reply in 800ms, mark offline/local rules
    setTimeout(() => {
      if (backendText && backendText.textContent === "Connecting...") {
        backendBadge.className = "backend-badge status-offline";
        backendText.textContent = "Local Rules Only";
      }
    }, 800);
  }

  /**
   * Load saved operating mode and deep scan model from storage.
   */
  function loadOperatingMode() {
    if (!chrome?.storage?.local) return;

    chrome.storage.local.get(["operating_mode", "deep_scan_model"], (stored) => {
      if (stored && stored.operating_mode && operatingModeSelect) {
        operatingModeSelect.value = stored.operating_mode;
      }
      if (stored && stored.deep_scan_model && deepScanModelSelect) {
        deepScanModelSelect.value = stored.deep_scan_model;
      }
    });
  }

  /**
   * Render state when deep multimodal scan is running in background.
   */
  function renderDeepScanningState(modelKey = null) {
    isDeepScanning = true;
    deepScanStartTime = performance.now();
    const activeKey = modelKey || (deepScanModelSelect ? deepScanModelSelect.value : "nvidia_llama_11b");
    const label = MODEL_LABELS[activeKey] || "Deep AI";

    if (btnMultimodalScan) {
      btnMultimodalScan.disabled = false;
      btnMultimodalScan.classList.add("btn-stop-scanning");
    }
    if (multimodalBtnIcon) multimodalBtnIcon.textContent = "⏹";
    if (multimodalBtnText) multimodalBtnText.textContent = "Stop Scan";

    if (riskSummaryEl) {
      riskSummaryEl.innerHTML = `<span style="color:#f87171;font-weight:600;">${label} Vision AI running in background. Click "Stop Scan" anytime to cancel.</span>`;
    }

    if (deepScanTimer) clearInterval(deepScanTimer);
    if (timingAiEl) timingAiEl.textContent = `${label}: Running (0.0s)`;
    deepScanTimer = setInterval(() => {
      const elapsed = ((performance.now() - deepScanStartTime) / 1000).toFixed(1);
      if (timingAiEl) timingAiEl.textContent = `${label}: Running (${elapsed}s)`;
    }, 100);
  }

  /**
   * Reset deep scanning button state back to ready.
   */
  function resetDeepScanningButton() {
    if (deepScanTimer) {
      clearInterval(deepScanTimer);
      deepScanTimer = null;
    }
    isDeepScanning = false;

    if (btnMultimodalScan) {
      btnMultimodalScan.disabled = false;
      btnMultimodalScan.classList.remove("btn-stop-scanning");
    }
    if (multimodalBtnIcon) multimodalBtnIcon.textContent = "⚡";
    if (multimodalBtnText) multimodalBtnText.textContent = "Deep Scan";
  }

  /**
   * Render state when fast scan is actively running in background.
   */
  function renderFastScanningState(startTime = null) {
    if (isFastScanning) return;
    isFastScanning = true;
    fastScanStartTime = startTime ? (performance.now() - Math.max(0, Date.now() - startTime)) : performance.now();
    setScanningVisualState();

    if (fastScanTimer) clearInterval(fastScanTimer);
    fastScanTimer = setInterval(() => {
      const elapsed = Math.max(0, (performance.now() - fastScanStartTime) / 1000).toFixed(1);
      if (timingScanEl) timingScanEl.textContent = `⏱️ Scanning... (${elapsed}s)`;

      if (chrome?.runtime?.sendMessage && activeTabId) {
        chrome.runtime.sendMessage({ type: "GET_TAB_SCAN", tabId: activeTabId }, (resp) => {
          if (resp && resp.scan && resp.scan.status !== "FAST_SCANNING") {
            clearInterval(fastScanTimer);
            fastScanTimer = null;
            isFastScanning = false;
            const elapsedMs = Math.round(performance.now() - fastScanStartTime);
            renderScanResults(resp.scan, elapsedMs);
          }
        });
      }
    }, 400);
  }

  /**
   * Load existing scan results from tab-scoped memory, origin storage, or page content script.
   * If the page has not been scanned yet, display the clean Start Scan initial state.
   */
  function loadScanData() {
    if (chrome?.runtime?.sendMessage && activeTabId) {
      chrome.runtime.sendMessage({ type: "GET_TAB_SCAN", tabId: activeTabId }, (resp) => {
        if (resp && resp.scan) {
          if (resp.scan.status === "FAST_SCANNING") {
            renderFastScanningState(resp.scan.startTime);
            return;
          }
          if (resp.scan.status === "DEEP_SCANNING") {
            renderDeepScanningState();
            return;
          }
          renderScanResults(resp.scan);
          return;
        }

        fetchOriginStorage();
      });
    } else {
      fetchOriginStorage();
    }
  }

  function fetchOriginStorage() {
    if (!chrome?.storage?.local) {
      renderEmptyState("Ready to scan.");
      return;
    }

    const storageKey = activeOrigin && activeOrigin !== "null" ? `scan_${activeOrigin}` : null;
    if (!storageKey) {
      renderEmptyState("Ready to scan.");
      return;
    }

    chrome.storage.local.get([storageKey], (data) => {
      const scan = data[storageKey];
      if (scan && (scan.findings || scan.risk_score !== undefined)) {
        renderScanResults(scan);
      } else if (activeTabId && chrome?.tabs?.sendMessage) {
        chrome.tabs.sendMessage(activeTabId, { type: "GET_PAGE_FINDINGS" }, (resp) => {
          if (chrome.runtime.lastError || !resp || !resp.hasScanned) {
            renderEmptyState("Ready to scan. Click 'Start Scan' to audit entire page.");
            return;
          }

          if (Array.isArray(resp.findings)) {
            const findings = resp.findings;
            const synthScore = Math.min(100, findings.length * 25);
            const syntheticScan = {
              risk_score: synthScore,
              risk_level: findings.length > 2 ? "high" : findings.length > 0 ? "medium" : "low",
              indicator_color: findings.length > 2 ? "red" : findings.length > 0 ? "yellow" : "green",
              findings_count: findings.length,
              findings: findings,
              explanation: `${findings.length} deceptive pattern(s) flagged on this page.`
            };
            renderScanResults(syntheticScan);
          } else {
            renderEmptyState("Ready to scan. Click 'Start Scan' to audit entire page.");
          }
        });
      } else {
        renderEmptyState("Ready to scan.");
      }
    });
  }

  /**
   * Set immediate visual scanning state across popup UI.
   */
  function setScanningVisualState() {
    if (btnRescan) {
      btnRescan.disabled = true;
      btnRescan.className = "btn btn-scanning";
    }
    if (scanBtnIcon) scanBtnIcon.textContent = "⏳";
    if (scanBtnText) scanBtnText.textContent = "Scanning Entire Page...";

    if (riskLevelEl) {
      riskLevelEl.className = "risk-level-badge risk-level-scanning";
      riskLevelEl.textContent = "SCANNING...";
    }
    if (riskScoreEl) riskScoreEl.textContent = "--";

    if (riskSummaryEl) {
      riskSummaryEl.innerHTML = '<span style="color:#38bdf8;font-weight:600;">Auditing entire webpage (DOM elements, text, banners, ads, footers)...</span>';
    }

    if (findingsList) {
      findingsList.innerHTML = '<div class="empty-state scanning-loader"><span style="display:inline-block;animation:spin 1s linear infinite;margin-right:6px;">⏳</span> Auditing full-page DOM elements, forms, links, and banners...</div>';
    }

    if (fastScanTimer) clearInterval(fastScanTimer);
    if (timingScanEl) timingScanEl.textContent = "⏱️ Scanning... (0.0s)";
    fastScanTimer = setInterval(() => {
      const elapsed = ((performance.now() - fastScanStartTime) / 1000).toFixed(1);
      if (timingScanEl) timingScanEl.textContent = `⏱️ Scanning... (${elapsed}s)`;
    }, 100);
  }

  /**
   * Reset scanning UI state on error or restriction.
   */
  function finishScanWithError(message) {
    if (fastScanTimer) {
      clearInterval(fastScanTimer);
      fastScanTimer = null;
    }
    isFastScanning = false;

    if (btnRescan) {
      btnRescan.disabled = false;
      btnRescan.className = "btn btn-start-scan";
    }
    if (scanBtnIcon) scanBtnIcon.textContent = "▶";
    if (scanBtnText) scanBtnText.textContent = "Start Scan";

    if (timingScanEl) timingScanEl.textContent = "⏱️ Scan: Not Started";
    if (riskLevelEl) {
      riskLevelEl.className = "risk-level-badge";
      riskLevelEl.textContent = "READY TO SCAN";
    }
    if (riskSummaryEl) riskSummaryEl.textContent = message;
    if (findingsList) {
      findingsList.innerHTML = `<div class="empty-state">${escapeHtml(message)}</div>`;
    }
  }

  /**
   * Start a full-page DOM scan with live progress timer and resilient injection.
   */
  /**
   * Start a full-page DOM scan with live progress timer and resilient injection.
   */
  function startFastScan() {
    if (isFastScanning || isDeepScanning) return;
    isFastScanning = true;
    fastScanStartTime = performance.now();
    clearActiveFilters();

    // Immediately trigger visual feedback
    setScanningVisualState();

    const mode = operatingModeSelect ? operatingModeSelect.value : "balanced";

    // Query active tab dynamically to ensure valid target
    if (!chrome?.tabs?.query) {
      setTimeout(() => {
        const elapsedMs = Math.round(performance.now() - fastScanStartTime);
        renderScanResults({ risk_score: 0, findings: [] }, elapsedMs);
      }, 500);
      return;
    }

    chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
      if (!tabs || !tabs[0] || !tabs[0].id) {
        finishScanWithError("No active tab found to scan.");
        return;
      }

      const currentTab = tabs[0];
      activeTabId = currentTab.id;

      if (currentTab.url) {
        try {
          const u = new URL(currentTab.url);
          activeOrigin = u.origin;
          if (siteDomain) siteDomain.textContent = u.hostname || "Current Tab";

          // Guard against internal browser pages
          if (u.protocol === "chrome:" || u.protocol === "edge:" || u.protocol === "about:" || u.protocol === "chrome-extension:") {
            finishScanWithError("Cannot scan browser internal pages. Navigate to any regular website.");
            return;
          }
        } catch {}
      }

      const executeAnalyze = (elements, textBlocks) => {
        chrome.runtime.sendMessage({
          type: "ANALYZE_DOM",
          tabId: activeTabId,
          mode: mode,
          payload: {
            origin: activeOrigin,
            title: siteDomain?.textContent || "Current Page",
            elements: elements,
            text_blocks: textBlocks,
            mode: mode
          }
        }, (res) => {
          const elapsedMs = Math.round(performance.now() - fastScanStartTime);
          isFastScanning = false;
          if (fastScanTimer) {
            clearInterval(fastScanTimer);
            fastScanTimer = null;
          }

          if (res && res.success && res.data) {
            renderScanResults(res.data, elapsedMs);
          } else {
            const err = (res && res.error) ? res.error : "Scan failed or backend offline.";
            finishScanWithError(err);
          }
        });
      };

      // Request elements directly from content script (instantaneous)
      chrome.tabs.sendMessage(activeTabId, { type: "GET_DOM_ELEMENTS" }, (domResp) => {
        const lastErr = chrome.runtime.lastError;
        if (lastErr || !domResp) {
          // Content script not yet attached to tab; inject programmatically
          console.info("[Ethical Eye] Tab not connected, injecting content script dynamically...");
          if (chrome.scripting) {
            chrome.scripting.insertCSS({
              target: { tabId: activeTabId },
              files: ["content.css"]
            }).catch(() => {});

            chrome.scripting.executeScript({
              target: { tabId: activeTabId },
              files: ["content.js"]
            }, () => {
              const injectErr = chrome.runtime.lastError;
              if (injectErr) {
                console.warn("[Ethical Eye] Script injection failed:", injectErr.message);
                finishScanWithError("Cannot inject scanner into this tab. Please refresh page and try again.");
                return;
              }

              // Retry DOM extraction on newly injected content script
              setTimeout(() => {
                chrome.tabs.sendMessage(activeTabId, { type: "GET_DOM_ELEMENTS" }, (retryDom) => {
                  const elements = (retryDom && Array.isArray(retryDom.elements)) ? retryDom.elements : [];
                  const textBlocks = (retryDom && Array.isArray(retryDom.text_blocks)) ? retryDom.text_blocks : [];
                  executeAnalyze(elements, textBlocks);
                });
              }, 150);
            });
          } else {
            finishScanWithError("Scanner extension permissions not active on this tab.");
          }
          return;
        }

        const elements = (domResp && Array.isArray(domResp.elements)) ? domResp.elements : [];
        const textBlocks = (domResp && Array.isArray(domResp.text_blocks)) ? domResp.text_blocks : [];
        executeAnalyze(elements, textBlocks);
      });
    });
  }

  /**
   * Determine if finding belongs to target pipeline stage.
   */
  function isStageMatch(f, stage) {
    if (!f) return false;
    if (stage === "all") return true;

    const s = String(f.stage || "").toLowerCase();
    const det = String(f.model_provenance || f.detector || "").toLowerCase();

    if (stage === "stage1") {
      if (s === "1" || s.includes("stage_1") || s.includes("text")) return true;
      if (det.includes("text") || det.includes("nlp") || det.includes("minilm") || det.includes("tfidf")) return true;
      return false;
    }

    if (stage === "stage2") {
      if (s === "2" || s.includes("stage_2") || s.includes("ui")) return true;
      if (det.includes("ad ") || det.includes("ad engine") || det.includes("gradientboosting") || det.includes("ui classifier") || det.includes("dom heur")) return true;
      return false;
    }

    if (stage === "stage3") {
      if (s === "3" || s.includes("stage_3") || s.includes("vis")) return true;
      if (det.includes("vision") || det.includes("visual") || det.includes("qwen") || det.includes("llama") || det.includes("gemma") || det.includes("nvidia") || det.includes("openrouter") || det.includes("gemini")) return true;
      return false;
    }

    return false;
  }

  function saveActiveFilters() {
    if (!chrome?.storage?.local || !activeTabId) return;
    chrome.storage.local.set({
      [`filter_${activeTabId}`]: {
        stage: activeStageTab,
        severity: activeSeverityFilter,
        category: activeCategoryFilter
      }
    });
  }

  function clearActiveFilters() {
    activeStageTab = "all";
    activeSeverityFilter = "all";
    activeCategoryFilter = null;
    if (chrome?.storage?.local && activeTabId) {
      chrome.storage.local.remove([`filter_${activeTabId}`]);
    }
  }

  function syncFilterButtonsUI() {
    if (stageTabsContainer) {
      stageTabsContainer.querySelectorAll(".stage-tab-btn").forEach(b => {
        b.classList.toggle("active-stage-tab", b.dataset.tab === activeStageTab);
      });
    }
    if (severityFilterBar) {
      severityFilterBar.querySelectorAll(".sev-filter-btn").forEach(b => {
        b.classList.toggle("active-sev-filter", b.dataset.severity === activeSeverityFilter);
      });
    }
    if (categoryPills) {
      categoryPills.querySelectorAll(".cat-pill").forEach(p => {
        const pCat = p.dataset.category || p.textContent.replace(/ /g, "_");
        p.classList.toggle("active-pill", Boolean(activeCategoryFilter && pCat === activeCategoryFilter));
      });
    }
  }

  /**
   * Apply active pipeline stage, category, and severity filter.
   */
  function applyStageFilter() {
    let items;
    if (activeStageTab === "all") {
      items = currentScanFindings;
    } else if (activeStageTab === "stage1") {
      items = (currentScanStages?.stage_1_text?.findings && currentScanStages.stage_1_text.findings.length > 0)
        ? currentScanStages.stage_1_text.findings
        : currentScanFindings.filter(f => isStageMatch(f, "stage1"));
    } else if (activeStageTab === "stage2") {
      items = (currentScanStages?.stage_2_ui?.findings)
        ? currentScanStages.stage_2_ui.findings
        : currentScanFindings.filter(f => isStageMatch(f, "stage2"));
    } else if (activeStageTab === "stage3") {
      items = (currentScanStages?.stage_3_visual?.findings && currentScanStages.stage_3_visual.findings.length > 0)
        ? currentScanStages.stage_3_visual.findings
        : currentScanFindings.filter(f => isStageMatch(f, "stage3"));
    } else {
      items = currentScanFindings.filter(f => isStageMatch(f, activeStageTab));
    }

    if (activeCategoryFilter) {
      items = items.filter(f => (f.pattern_category || "").toLowerCase() === activeCategoryFilter.toLowerCase());
    }

    updateSeverityCounts(items);

    if (activeSeverityFilter && activeSeverityFilter !== "all") {
      items = items.filter(f => {
        const sev = String(f.severity || "medium").toLowerCase();
        if (activeSeverityFilter === "high") return sev === "high" || sev === "critical";
        return sev === activeSeverityFilter;
      });
    }

    if (stageInfoBanner && stageBannerDesc && stageBannerModel) {
      const stages = currentScanStages;
      if (activeStageTab === "stage1") {
        const s1 = stages?.stage_1_text;
        const dur = s1?.duration_ms ? ` (${Math.round(s1.duration_ms)}ms)` : "";
        stageBannerDesc.textContent = `Stage 1: Textual NLP${dur}`;
        stageBannerModel.textContent = s1?.model_used || "DistilBERT INT8 + Rules";
        stageInfoBanner.style.display = "flex";
      } else if (activeStageTab === "stage2") {
        const s2 = stages?.stage_2_ui;
        const dur = s2?.duration_ms ? ` (${Math.round(s2.duration_ms)}ms)` : "";
        stageBannerDesc.textContent = `Stage 2: UI & Ad Engine${dur}`;
        stageBannerModel.textContent = s2?.model_used || "Ad Engine + UI GBT";
        stageInfoBanner.style.display = "flex";
      } else if (activeStageTab === "stage3") {
        const s3 = stages?.stage_3_visual;
        const dur = s3?.duration_ms ? ` (${Math.round(s3.duration_ms)}ms)` : "";
        stageBannerDesc.textContent = `Stage 3: Deep AI Vision${dur}`;
        stageBannerModel.textContent = s3?.model_name || s3?.model_used || "Deep Vision AI";
        stageInfoBanner.style.display = "flex";
      } else {
        stageBannerDesc.textContent = `Unified Multi-Stage View (${currentScanFindings.length} findings)`;
        stageBannerModel.textContent = "All 3 Stages Active";
        stageInfoBanner.style.display = "flex";
      }
    }

    renderFindingsListItems(items);

    // Sync on-page highlights with the active stage / severity / category filter
    if (activeTabId && chrome?.tabs?.sendMessage && (!toggleHighlights || toggleHighlights.checked)) {
      chrome.tabs.sendMessage(activeTabId, {
        type: "RENDER_HIGHLIGHTS",
        findings: items
      }, () => {
        if (chrome.runtime.lastError) {}
      });
    }
  }

  /**
   * Update counts on severity filter pills.
   */
  function updateSeverityCounts(items) {
    const list = Array.isArray(items) ? items : [];
    const highCount = list.filter(f => {
      const s = String(f.severity || "medium").toLowerCase();
      return s === "high" || s === "critical";
    }).length;
    const medCount = list.filter(f => String(f.severity || "medium").toLowerCase() === "medium").length;
    const lowCount = list.filter(f => String(f.severity || "medium").toLowerCase() === "low").length;

    const elAll = document.getElementById("sev-count-all");
    const elHigh = document.getElementById("sev-count-high");
    const elMed = document.getElementById("sev-count-medium");
    const elLow = document.getElementById("sev-count-low");
    if (elAll) elAll.textContent = String(list.length);
    if (elHigh) elHigh.textContent = String(highCount);
    if (elMed) elMed.textContent = String(medCount);
    if (elLow) elLow.textContent = String(lowCount);
  }

  /**
   * Render findings list items (supporting interactive stage/category/severity filtering and click-to-locate).
   */
  function renderFindingsListItems(items) {
    if (!findingsList) return;
    findingsList.innerHTML = "";
    if (!items || items.length === 0) {
      findingsList.innerHTML = '<div class="empty-state">No findings matching active filter.</div>';
      return;
    }
    items.forEach((f) => {
      const item = document.createElement("div");
      item.className = "finding-item";
      item.title = "Click to locate element on page and view explanation modal";

      const categoryText = (f.pattern_category || "dark_pattern").replace(/_/g, " ");
      const confScore = Math.round((typeof f.confidence === "number" ? f.confidence : 0.8) * 100);
      const rawSev = String(f.severity || "medium").toLowerCase();
      const severityLevel = rawSev === "critical" ? "high" : rawSev;
      const severityLabel = rawSev === "critical" ? "Critical" : rawSev === "high" ? "High" : rawSev === "low" ? "Low" : "Medium";
      const reviewNotice = f.needs_review ? ` • ⚠ Review` : "";

      item.innerHTML = `
        <div class="finding-item-info">
          <span class="finding-item-title">${escapeHtml(f.title || categoryText)}</span>
          <span class="finding-item-meta">${escapeHtml(categoryText)} • ${confScore}% confidence${reviewNotice}</span>
        </div>
        <div class="finding-item-actions">
          <span class="finding-item-badge badge-${severityLevel}-chip">${escapeHtml(severityLabel)}</span>
          <button class="btn-locate-chip" title="Scroll to this element on page">🎯 Locate</button>
        </div>
      `;

      // Click card or Locate button to scroll and highlight on page
      const locateBtn = item.querySelector(".btn-locate-chip");
      const triggerLocate = (e) => {
        if (e) e.stopPropagation();
        item.style.borderColor = "#38bdf8";
        if (locateBtn) locateBtn.textContent = "📍 Locating...";
        setTimeout(() => {
          item.style.borderColor = "";
          if (locateBtn) locateBtn.textContent = "🎯 Locate";
        }, 1200);

        if (activeTabId && chrome?.tabs?.sendMessage) {
          chrome.tabs.sendMessage(activeTabId, {
            type: "SCROLL_TO_FINDING",
            selector: f.element_selector,
            finding_id: f.finding_id,
            finding: f
          }, () => {
            if (chrome.runtime.lastError) {}
          });
        }
      };

      if (locateBtn) locateBtn.addEventListener("click", triggerLocate);
      item.addEventListener("click", triggerLocate);

      findingsList.appendChild(item);
    });
  }

  /**
   * Render scan findings, gauges, pills, and metrics into popup DOM only once completed.
   */
  function renderScanResults(scan, elapsedMs = null) {
    if (!scan) return;

    if (fastScanTimer) {
      clearInterval(fastScanTimer);
      fastScanTimer = null;
    }
    isFastScanning = false;
    resetDeepScanningButton();

    const score = Math.round(scan.risk_score || 0);
    const findings = Array.isArray(scan.findings) ? scan.findings : [];
    currentScanFindings = findings;
    currentScanStages = scan.stages || null;

    // 1. Numerical Score & Count
    if (riskScoreEl) riskScoreEl.textContent = String(score);
    if (findingsCountEl) findingsCountEl.textContent = String(findings.length);
    if (riskSummaryEl) {
      riskSummaryEl.textContent = scan.explanation || (findings.length > 0
        ? `${findings.length} dark pattern(s) detected across full page.`
        : "No known deceptive patterns detected. Note: Does not guarantee site safety.");
    }

    // 2. Scan Duration Telemetry
    if (timingScanEl) {
      const totalDuration = elapsedMs || (typeof scan.page_scan_duration_ms === "number" ? Math.round(scan.page_scan_duration_ms) : null);
      if (totalDuration !== null) {
        if (totalDuration >= 1000) {
          timingScanEl.textContent = `⏱️ Scan: Completed in ${(totalDuration / 1000).toFixed(1)}s`;
        } else {
          timingScanEl.textContent = `⏱️ Scan: Completed in ${totalDuration}ms`;
        }
      } else {
        timingScanEl.textContent = "⏱️ Scan: Completed";
      }
    }

    // 3. AI Vision Latency
    if (timingAiEl && !isDeepScanning) {
      const activeModelKey = deepScanModelSelect ? deepScanModelSelect.value : "nvidia_llama_11b";
      const modelLabel = MODEL_LABELS[activeModelKey] || "⚡ Deep Scan";
      if (typeof scan.qwen_latency_ms === "number" && scan.qwen_latency_ms > 0) {
        timingAiEl.textContent = `${modelLabel}: Completed in ${(scan.qwen_latency_ms / 1000).toFixed(1)}s`;
      } else {
        timingAiEl.textContent = `${modelLabel}: Ready`;
      }
    }

    // 4. Update Button State to Rescan
    if (btnRescan) {
      btnRescan.disabled = false;
      btnRescan.classList.remove("btn-start-scan");
      btnRescan.classList.add("btn-secondary");
    }
    if (scanBtnIcon) scanBtnIcon.textContent = "↻";
    if (scanBtnText) scanBtnText.textContent = "Rescan";

    // 5. Executive Deceptive Strategy Summary Card
    if (executiveSummarySection && executiveSummaryText) {
      if (scan.executive_summary) {
        executiveSummaryText.textContent = scan.executive_summary;
        executiveSummarySection.style.display = "block";
      } else if (findings.length > 0) {
        executiveSummaryText.textContent = "Deceptive patterns identified on this page aim to guide or constrain user choices. Exercise vigilance before proceeding with transactions or sharing personal data.";
        executiveSummarySection.style.display = "block";
      } else {
        executiveSummarySection.style.display = "none";
      }
    }

    // 6. SVG Gauge Animation
    if (gaugeFill) {
      const clamped = Math.min(100, Math.max(0, score));
      const circumference = 125.6;
      const offset = circumference * (1 - clamped / 100);
      gaugeFill.style.strokeDashoffset = String(offset);

      let strokeColor = "#10b981"; // green
      if (score > 65 || scan.indicator_color === "red") {
        strokeColor = "#ef4444";
      } else if (score > 25 || scan.indicator_color === "yellow") {
        strokeColor = "#f59e0b";
      }
      gaugeFill.style.stroke = strokeColor;
    }

    // 7. Risk Level Badge
    if (riskLevelEl) {
      riskLevelEl.className = "risk-level-badge";
      if (score > 65 || scan.indicator_color === "red") {
        riskLevelEl.textContent = "HIGH RISK";
        riskLevelEl.classList.add("risk-level-high");
      } else if (score > 25 || scan.indicator_color === "yellow") {
        riskLevelEl.textContent = "MODERATE RISK";
        riskLevelEl.classList.add("risk-level-medium");
      } else {
        riskLevelEl.textContent = "LOW RISK";
      }
    }

    // 8. Stage Tab Badges & Counts
    const s1Count = scan.stages?.stage_1_text?.findings?.length ?? findings.filter(f => isStageMatch(f, "stage1")).length;
    const s2Count = scan.stages?.stage_2_ui?.findings?.length ?? findings.filter(f => isStageMatch(f, "stage2")).length;
    const s3Count = scan.stages?.stage_3_visual?.findings?.length ?? findings.filter(f => isStageMatch(f, "stage3")).length;

    if (tabCountAll) tabCountAll.textContent = String(findings.length);
    if (tabCountStage1) tabCountStage1.textContent = String(s1Count);
    if (tabCountStage2) tabCountStage2.textContent = String(s2Count);
    if (tabCountStage3) tabCountStage3.textContent = String(s3Count);

    // 9. Categories & Confidence
    const uniqueCategories = new Set(findings.map((f) => f.pattern_category || "unknown"));
    if (categoriesCountEl) categoriesCountEl.textContent = String(uniqueCategories.size);

    if (findings.length > 0) {
      const totalConf = findings.reduce((acc, f) => acc + (typeof f.confidence === "number" ? f.confidence : 0.8), 0);
      const avgConf = Math.round((totalConf / findings.length) * 100);
      if (confidenceValEl) confidenceValEl.textContent = `${avgConf}%`;

      // Render category pills with interactive filter toggle
      if (categoryPills && categoriesSection) {
        categoryPills.innerHTML = "";
        uniqueCategories.forEach((cat) => {
          const pill = document.createElement("span");
          pill.className = "cat-pill";
          pill.dataset.category = cat;
          pill.title = "Click to filter findings by " + String(cat).replace(/_/g, " ");
          pill.textContent = String(cat).replace(/_/g, " ");
          pill.addEventListener("click", () => {
            if (activeCategoryFilter === cat) {
              activeCategoryFilter = null;
            } else {
              activeCategoryFilter = cat;
            }
            syncFilterButtonsUI();
            saveActiveFilters();
            applyStageFilter();
          });
          categoryPills.appendChild(pill);
        });
        categoriesSection.style.display = "flex";
      }

      // Restore persisted tab filter if available (e.g., when re-opening popup)
      if (chrome?.storage?.local && activeTabId) {
        const filterKey = `filter_${activeTabId}`;
        chrome.storage.local.get([filterKey], (stored) => {
          const saved = stored && stored[filterKey];
          if (saved) {
            activeStageTab = saved.stage || "all";
            activeSeverityFilter = saved.severity || "all";
            activeCategoryFilter = saved.category || null;
            if (activeCategoryFilter && !uniqueCategories.has(activeCategoryFilter)) {
              activeCategoryFilter = null;
            }
          }
          syncFilterButtonsUI();
          applyStageFilter();
          if (findingsList && findingsList.querySelector(".empty-state") && findings.length > 0 && (activeSeverityFilter !== "all" || activeStageTab !== "all" || activeCategoryFilter)) {
            clearActiveFilters();
            syncFilterButtonsUI();
            applyStageFilter();
          }
        });
      } else {
        syncFilterButtonsUI();
        applyStageFilter();
      }
    } else {
      if (confidenceValEl) confidenceValEl.textContent = "--";
      if (categoriesSection) categoriesSection.style.display = "none";
      updateSeverityCounts([]);
      if (findingsList) {
        findingsList.innerHTML = '<div class="empty-state">No known dark patterns detected on this page. Note: Does not guarantee site safety; exercise standard caution.</div>';
      }
      if (stageInfoBanner) stageInfoBanner.style.display = "none";
    }
  }

  /**
   * Render initial un-scanned state with prominent Start Scan button.
   */
  function renderEmptyState(message = null) {
    if (fastScanTimer) {
      clearInterval(fastScanTimer);
      fastScanTimer = null;
    }
    isFastScanning = false;
    resetDeepScanningButton();
    currentScanFindings = [];
    currentScanStages = null;
    activeSeverityFilter = "all";
    if (severityFilterBar) {
      severityFilterBar.querySelectorAll(".sev-filter-btn").forEach(b => {
        b.classList.toggle("active-sev-filter", b.dataset.severity === "all");
      });
    }
    updateSeverityCounts([]);

    if (riskScoreEl) riskScoreEl.textContent = "--";
    if (findingsCountEl) findingsCountEl.textContent = "0";
    if (categoriesCountEl) categoriesCountEl.textContent = "0";
    if (confidenceValEl) confidenceValEl.textContent = "--";
    if (gaugeFill) gaugeFill.style.strokeDashoffset = "125.6";
    if (timingScanEl) timingScanEl.textContent = "⏱️ Scan: Not Started";
    if (timingAiEl) timingAiEl.textContent = "⚡ Deep AI: Idle";
    if (executiveSummarySection) executiveSummarySection.style.display = "none";

    if (tabCountAll) tabCountAll.textContent = "0";
    if (tabCountStage1) tabCountStage1.textContent = "0";
    if (tabCountStage2) tabCountStage2.textContent = "0";
    if (tabCountStage3) tabCountStage3.textContent = "0";
    if (stageInfoBanner) stageInfoBanner.style.display = "none";

    if (riskLevelEl) {
      riskLevelEl.className = "risk-level-badge";
      riskLevelEl.textContent = "READY TO SCAN";
    }

    if (riskSummaryEl) {
      riskSummaryEl.textContent = message || "Click 'Start Scan' to audit entire page (text, buttons, ads, banners, & footers).";
    }

    if (categoriesSection) categoriesSection.style.display = "none";
    if (findingsList) {
      findingsList.innerHTML = `<div class="empty-state">Click "Start Scan" below to audit the entire webpage.</div>`;
    }

    if (btnRescan) {
      btnRescan.disabled = false;
      btnRescan.classList.add("btn-start-scan");
      btnRescan.classList.remove("btn-secondary");
    }
    if (scanBtnIcon) scanBtnIcon.textContent = "▶";
    if (scanBtnText) scanBtnText.textContent = "Start Scan";
  }

  /**
   * Sanitize text strings before injection into DOM templates.
   */
  function escapeHtml(str) {
    if (!str) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  /**
   * Bind click and change event handlers.
   */
  function bindEventListeners() {
    // 1. Operating mode change
    if (operatingModeSelect) {
      operatingModeSelect.addEventListener("change", (e) => {
        const mode = e.target.value;
        if (chrome?.storage?.local) {
          chrome.storage.local.set({ operating_mode: mode });
        }
        if (activeTabId && chrome?.tabs?.sendMessage) {
          startFastScan();
        }
      });
    }

    // 1b. Severity Filter Pills
    if (severityFilterBar) {
      severityFilterBar.querySelectorAll(".sev-filter-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          activeSeverityFilter = btn.dataset.severity || "all";
          syncFilterButtonsUI();
          saveActiveFilters();
          applyStageFilter();
        });
      });
    }

    // 2. Deep Scan Model Selector change
    if (deepScanModelSelect) {
      deepScanModelSelect.addEventListener("change", (e) => {
        const val = e.target.value;
        if (chrome?.storage?.local) {
          chrome.storage.local.set({ deep_scan_model: val });
        }
        const label = MODEL_LABELS[val] || "Deep AI";
        if (timingAiEl && !isDeepScanning) {
          timingAiEl.textContent = `${label}: Ready`;
        }
      });
    }

    // 3. NVIDIA API Key Modal handlers
    if (btnConfigKey) {
      btnConfigKey.addEventListener("click", () => {
        if (!apiKeyModal) return;
        apiKeyModal.style.display = "flex";
        if (apiStatusText) apiStatusText.textContent = "Checking configuration status...";
        if (chrome?.runtime?.sendMessage) {
          chrome.runtime.sendMessage({ type: "GET_NVIDIA_CONFIG" }, (resp) => {
            if (resp && resp.success && resp.data) {
              const cfg = resp.data;
              if (cfg.is_configured) {
                if (apiStatusDot) apiStatusDot.className = "status-indicator-dot active";
                if (apiStatusText) apiStatusText.textContent = "NVIDIA NIM Key Active & Ready";
              } else {
                if (apiStatusDot) apiStatusDot.className = "status-indicator-dot inactive";
                if (apiStatusText) apiStatusText.textContent = "No API Key Set (Runs Local Qwen on CPU)";
              }
            } else {
              if (apiStatusDot) apiStatusDot.className = "status-indicator-dot inactive";
              if (apiStatusText) apiStatusText.textContent = "Backend Offline (Local Rules Only)";
            }
          });
        }
      });
    }

    if (btnCloseApiModal) {
      btnCloseApiModal.addEventListener("click", () => {
        if (apiKeyModal) apiKeyModal.style.display = "none";
      });
    }

    if (apiKeyModal) {
      apiKeyModal.addEventListener("click", (e) => {
        if (e.target === apiKeyModal) apiKeyModal.style.display = "none";
      });
    }

    if (btnSaveNvidiaKey && inputNvidiaKey) {
      btnSaveNvidiaKey.addEventListener("click", () => {
        const key = inputNvidiaKey.value.trim();
        if (!key || key.length < 10) {
          alert("Please enter a valid NVIDIA API Key (e.g. nvapi-...) from build.nvidia.com");
          return;
        }
        btnSaveNvidiaKey.disabled = true;
        btnSaveNvidiaKey.textContent = "Saving...";
        if (chrome?.runtime?.sendMessage) {
          chrome.runtime.sendMessage({ type: "SET_NVIDIA_KEY", api_key: key }, (resp) => {
            btnSaveNvidiaKey.disabled = false;
            btnSaveNvidiaKey.textContent = "Save Key";
            if (resp && resp.success) {
              if (apiStatusDot) apiStatusDot.className = "status-indicator-dot active";
              if (apiStatusText) apiStatusText.textContent = "Key Saved & Activated!";
              inputNvidiaKey.value = "";
              setTimeout(() => {
                if (apiKeyModal) apiKeyModal.style.display = "none";
              }, 700);
            } else {
              alert("Error saving key: " + (resp?.error || "Unknown"));
            }
          });
        }
      });
    }

    // 4. Start Scan / Rescan button
    if (btnRescan) {
      btnRescan.addEventListener("click", () => {
        startFastScan();
      });
    }

    // 5. Clean Reload button - clears highlights, resets tab state, and starts clean scan
    if (btnCleanReload) {
      btnCleanReload.addEventListener("click", () => {
        btnCleanReload.style.transform = "rotate(360deg)";
        if (chrome?.runtime?.sendMessage) {
          chrome.runtime.sendMessage({ type: "RESET_AND_CLEAN_RELOAD", tabId: activeTabId, origin: activeOrigin }, () => {
            if (activeOrigin && chrome?.storage?.local) {
              chrome.storage.local.remove([`scan_${activeOrigin}`]);
            }
            if (activeTabId && chrome?.tabs?.sendMessage) {
              chrome.tabs.sendMessage(activeTabId, { type: "RESET_AND_CLEAN_RELOAD" });
            }
            renderEmptyState("Cache wiped and page clean-reloaded. Click 'Start Scan' to audit.");
            btnCleanReload.style.transform = "";
          });
        }
      });
    }

    // 6. Deep Scan button - supports model selection & cancel/stop while running
    if (btnMultimodalScan) {
      btnMultimodalScan.addEventListener("click", () => {
        const chosenModel = deepScanModelSelect ? deepScanModelSelect.value : "nvidia_llama_11b";
        const label = MODEL_LABELS[chosenModel] || "Deep AI";

        if (isDeepScanning) {
          // Immediately stop/cancel active deep scan
          if (chrome?.runtime?.sendMessage) {
            chrome.runtime.sendMessage({ type: "CANCEL_DEEP_SCAN", tabId: activeTabId }, () => {
              resetDeepScanningButton();
              if (timingAiEl) timingAiEl.textContent = `${label}: Cancelled`;
              if (riskSummaryEl) {
                riskSummaryEl.textContent = "Deep scan cancelled by user.";
              }
              loadScanData();
            });
          }
          return;
        }

        renderDeepScanningState(chosenModel);
        const mode = operatingModeSelect ? operatingModeSelect.value : "balanced";

        if (activeTabId && chrome?.tabs?.sendMessage && chrome?.runtime?.sendMessage) {
          chrome.tabs.sendMessage(activeTabId, { type: "GET_DOM_ELEMENTS" }, (domResp) => {
            const elements = (domResp && Array.isArray(domResp.elements)) ? domResp.elements : [];
            const textBlocks = (domResp && Array.isArray(domResp.text_blocks)) ? domResp.text_blocks : [];

            chrome.runtime.sendMessage({
              type: "ANALYZE_MULTIMODAL",
              tabId: activeTabId,
              vision_model: chosenModel,
              payload: {
                origin: activeOrigin,
                title: siteDomain?.textContent || "Current Page",
                elements: elements,
                text_blocks: textBlocks,
                vision_model: chosenModel
              },
              mode: mode
            }, (res) => {
              const durationMs = Math.round(performance.now() - deepScanStartTime);
              resetDeepScanningButton();

              if (res && res.success && res.data) {
                if (timingAiEl) {
                  timingAiEl.textContent = `${label}: Completed in ${(durationMs / 1000).toFixed(1)}s`;
                }
                renderScanResults(res.data);
              } else {
                const err = (res && res.error) ? res.error : "Deep scan finished or backend offline.";
                if (timingAiEl) timingAiEl.textContent = `${label}: Completed`;
                if (riskSummaryEl) riskSummaryEl.textContent = `Deep scan: ${err}`;
                loadScanData();
              }
            });
          });
        } else {
          resetDeepScanningButton();
        }
      });
    }

    // 7. Toggle highlights switch
    if (toggleHighlights) {
      toggleHighlights.addEventListener("change", (e) => {
        if (activeTabId && chrome?.tabs?.sendMessage) {
          const isVisible = Boolean(e.target.checked);
          chrome.tabs.sendMessage(activeTabId, {
            type: "TOGGLE_HIGHLIGHTS",
            visible: isVisible
          }, () => {
            if (chrome.runtime.lastError) {}
            if (isVisible && currentScanFindings.length > 0) {
              applyStageFilter();
            }
          });
        }
      });
    }

    // 8. Open analytics dashboard
    if (btnDashboard) {
      btnDashboard.addEventListener("click", () => {
        if (chrome?.runtime?.sendMessage) {
          chrome.runtime.sendMessage({ type: "OPEN_DASHBOARD" });
        }
      });
    }

    // 9. Multi-stage pipeline tab switching
    const stageTabs = [
      { el: tabAll, tab: "all" },
      { el: tabStage1, tab: "stage1" },
      { el: tabStage2, tab: "stage2" },
      { el: tabStage3, tab: "stage3" }
    ];

    stageTabs.forEach(({ el, tab }) => {
      if (el) {
        el.addEventListener("click", () => {
          activeStageTab = tab;
          stageTabs.forEach(({ el: b }) => b?.classList.remove("active-stage-tab"));
          el.classList.add("active-stage-tab");
          saveActiveFilters();
          applyStageFilter();
        });
      }
    });

    // 10. Cloud Vision API Key Configuration Modal Listeners
    if (btnConfigKey) {
      btnConfigKey.addEventListener("click", openApiKeyModal);
    }
    if (btnCloseApiModal) {
      btnCloseApiModal.addEventListener("click", closeApiKeyModal);
    }
    if (apiKeyModal) {
      apiKeyModal.addEventListener("click", (e) => {
        if (e.target === apiKeyModal) closeApiKeyModal();
      });
    }
    if (btnSaveNvidiaKey) {
      btnSaveNvidiaKey.addEventListener("click", saveCloudApiKey);
    }
    if (inputNvidiaKey) {
      inputNvidiaKey.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          saveCloudApiKey();
        }
      });
    }
  }

  /**
   * Open Cloud Vision API Key Modal and check configured keys.
   */
  function openApiKeyModal() {
    if (!apiKeyModal) return;
    apiKeyModal.style.display = "flex";
    if (keySaveFeedback) {
      keySaveFeedback.style.display = "none";
      keySaveFeedback.textContent = "";
    }
    fetchApiConfigStatus();
  }

  /**
   * Close Cloud Vision API Key Modal.
   */
  function closeApiKeyModal() {
    if (!apiKeyModal) return;
    apiKeyModal.style.display = "none";
  }

  /**
   * Query backend configuration to show provider status badges.
   */
  function fetchApiConfigStatus() {
    if (!apiStatusText || !apiStatusDot) return;
    apiStatusText.textContent = "Checking providers...";
    apiStatusDot.style.background = "#94a3b8";

    fetch("http://127.0.0.1:8000/api/v1/config/nvidia", { method: "GET" })
      .then((r) => r.json())
      .then((data) => {
        const nv = Boolean(data.nvidia_configured);
        const or = Boolean(data.openrouter_configured);

        if (nv && or) {
          apiStatusDot.style.background = "#10b981";
          apiStatusText.textContent = "OpenRouter (✓) & NVIDIA NIM (✓) Active";
        } else if (or) {
          apiStatusDot.style.background = "#10b981";
          apiStatusText.textContent = "OpenRouter (✓) Active | NVIDIA Unset";
        } else if (nv) {
          apiStatusDot.style.background = "#10b981";
          apiStatusText.textContent = "NVIDIA NIM (✓) Active | OpenRouter Unset";
        } else {
          apiStatusDot.style.background = "#f59e0b";
          apiStatusText.textContent = "No Cloud Keys Set (Local Qwen active)";
        }
      })
      .catch(() => {
        apiStatusDot.style.background = "#ef4444";
        apiStatusText.textContent = "Backend offline (http://127.0.0.1:8000)";
      });
  }

  /**
   * Save OpenRouter or NVIDIA NIM API Key to backend and local .env.
   */
  function saveCloudApiKey() {
    if (!inputNvidiaKey || !btnSaveNvidiaKey) return;
    const rawKey = inputNvidiaKey.value.trim();
    if (!rawKey || rawKey.length < 10) {
      if (keySaveFeedback) {
        keySaveFeedback.textContent = "Key too short (must be at least 10 chars).";
        keySaveFeedback.style.color = "#ef4444";
        keySaveFeedback.style.display = "block";
      }
      return;
    }

    const providerSelectVal = selectKeyProvider ? selectKeyProvider.value : "auto";
    let provider = providerSelectVal;
    if (provider === "auto") {
      provider = rawKey.startsWith("sk-or-") ? "openrouter" : "nvidia_nim";
    }

    btnSaveNvidiaKey.disabled = true;
    btnSaveNvidiaKey.textContent = "Saving...";

    fetch("http://127.0.0.1:8000/api/v1/config/nvidia", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ api_key: rawKey, provider: provider })
    })
      .then((r) => {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then((data) => {
        btnSaveNvidiaKey.disabled = false;
        btnSaveNvidiaKey.textContent = "Save Key";
        inputNvidiaKey.value = "";
        if (keySaveFeedback) {
          keySaveFeedback.textContent = data.message || "Key saved successfully!";
          keySaveFeedback.style.color = "#10b981";
          keySaveFeedback.style.display = "block";
        }
        fetchApiConfigStatus();
      })
      .catch((err) => {
        btnSaveNvidiaKey.disabled = false;
        btnSaveNvidiaKey.textContent = "Save Key";
        if (keySaveFeedback) {
          keySaveFeedback.textContent = "Error saving key: " + err.message;
          keySaveFeedback.style.color = "#ef4444";
          keySaveFeedback.style.display = "block";
        }
      });
  }
})();
