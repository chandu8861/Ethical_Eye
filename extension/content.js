/**
 * Ethical Eye - Content Script
 * Privacy-preserving visible DOM inspector, evidence-grounded highlighter, and in-browser rule engine.
 */

(function () {
  if (window.__ETHICAL_EYE_INITIALIZED__) return;
  window.__ETHICAL_EYE_INITIALIZED__ = true;

  let currentFindings = [];
  let currentStages = null;
  let highlightsVisible = true;
  let isScanning = false;
  let popoverEl = null;
  let modalBackdropEl = null;

  function ensureOverlayHost() {
    let host = document.getElementById("ethical-eye-overlay-host");
    if (host && host.shadowRoot) return host;
    if (!document.body) return null;
    host = document.createElement("div");
    host.id = "ethical-eye-overlay-host";
    host.style.all = "initial";
    const shadow = host.attachShadow({ mode: "open" });
    const style = document.createElement("style");
    style.textContent = ".ee-highlight,.ee-badge{display:inline-block;margin:2px;padding:2px 6px;border-radius:4px;background:#ef4444;color:#fff;font-size:11px;font-weight:700;}";
    shadow.appendChild(style);
    document.body.appendChild(host);
    return host;
  }

  const MAX_ELEMENTS = 600;
  const MAX_TEXT_BLOCKS = 300;
  const SLICE_MS = 12;

  const TEXT_SELECTORS = "p, h1, h2, h3, h4, h5, h6, label, blockquote, li, section, article, div[class*='notice'], div[class*='banner'], div[class*='cookie'], div[class*='terms'], div[class*='policy'], div[class*='pricing'], span[class*='disclaimer']";

  const UI_SELECTORS = "button, a, input, select, textarea, [role='button'], [role='checkbox'], div.countdown, div.timer, [class*='countdown'], [class*='banner'], [class*='modal'], [class*='dialog'], ins.adsbygoogle, [id*='google_ads'], [class*='ad-container'], [class*='advertisement'], [class*='sponsored'], [id*='sponsored'], [data-ad-slot], [class*='native-ad'], [class*='sponsor'], [aria-label*='advertisement'], s, del, strike, [class*='price'], [class*='discount'], [class*='badge'], [class*='tag'], [class*='rating'], [class*='review'], [class*='genius'], [class*='deal'], [class*='card'], [class*='property'], [data-testid*='price'], [data-testid*='property-card'], iframe[src*='doubleclick'], [id*='taboola'], [id*='outbrain'], [class*='criteo']";

  function escapeHtml(str) {
    if (!str) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  // Stable CSS selector generator: prefers data-testetid, unique #id, or short structural path;
  // validates every selector against root.querySelector() before returning.
  function generateStableSelector(el, root) {
    if (!el || el.nodeType !== 1) return "";
    root = root || document;
    // 1. data-testid (preferred)
    const testid = el.getAttribute("data-testid");
    if (testid) {
      const cand = `[data-testid="${CSS.escape(testid)}"]`;
      try {
        if (root.querySelector(cand) === el) return cand;
      } catch (_) {}
    }
    // 2. unique id
    if (el.id) {
      const cand = `#${CSS.escape(el.id)}`;
      try {
        if (root.querySelector(cand) === el) return cand;
      } catch (_) {}
    }
    // 3. short structural path
    const path = [];
    let cur = el;
    while (cur && cur.nodeType === 1 && cur !== root && cur.tagName !== "BODY" && cur.tagName !== "HTML") {
      let seg = cur.nodeName.toLowerCase();
      const classes = (cur.className || "").trim().split(/\s+/).filter(Boolean).filter(c => !c.startsWith("ethical-eye"));
      if (classes.length > 0) seg += `.${CSS.escape(classes[0])}`;
      let nth = 1;
      let sib = cur;
      while ((sib = sib.previousElementSibling)) {
        if (sib.nodeName.toLowerCase() === cur.nodeName.toLowerCase()) nth++;
      }
      if (nth > 1) seg += `:nth-of-type(${nth})`;
      path.unshift(seg);
      cur = cur.parentElement;
      if (cur && (cur.tagName === "BODY" || cur.tagName === "HTML")) break;
    }
    let selector = path.join(" > ") || el.nodeName.toLowerCase();
    try {
      if (root.querySelector(selector) === el) return selector;
    } catch (_) {}
    return selector;
  }

  // Backwards-compatible wrapper used by highlight rendering.
  function getSelector(el) {
    return generateStableSelector(el, document);
  }

  // Calculate contrast ratio from computed RGB
  function parseRgb(colorStr) {
    const match = colorStr.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/i);
    return match ? [parseInt(match[1]), parseInt(match[2]), parseInt(match[3])] : [0, 0, 0];
  }

  function getLuminance([r, g, b]) {
    const a = [r, g, b].map(v => {
      v /= 255;
      return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
    });
    return a[0] * 0.2126 + a[1] * 0.7152 + a[2] * 0.0722;
  }

  function getContrast(rgb1, rgb2) {
    const l1 = getLuminance(rgb1);
    const l2 = getLuminance(rgb2);
    const brightest = Math.max(l1, l2);
    const darkest = Math.min(l1, l2);
    return (brightest + 0.05) / (darkest + 0.05);
  }

  // Redact sensitive values from extracted text (email, phone, OTP, card, password patterns).
  function scrubText(text) {
    if (!text) return "";
    return String(text)
      .replace(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/gi, "[EMAIL]")
      .replace(/\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b/g, "[PHONE]")
      .replace(/\b\d{6}\b/g, "[OTP]")
      .replace(/\b\d{4}[-.\s]?\d{4}[-.\s]?\d{4}[-.\s]?\d{4}\b/g, "[CARD]")
      .replace(/[^\s]{0,20}(?:password|passwd|pwd)[^\s]{0,40}/gi, "[REDACTED]");
  }

  // Safeguard against private/sensitive inputs.
  function isPrivateInput(el) {
    const tag = el.tagName.toUpperCase();
    if (tag !== "INPUT" && tag !== "TEXTAREA") return false;
    const inpType = (el.type || "").toLowerCase();
    const inpName = (el.name || "").toLowerCase();
    const inpId = (el.id || "").toLowerCase();
    const inpAuto = (el.autocomplete || "").toLowerCase();
    return (
      inpType === "password" || inpType === "hidden" ||
      inpName.includes("card") || inpId.includes("card") ||
      inpName.includes("cvv") || inpId.includes("cvv") ||
      inpName.includes("pass") || inpId.includes("pass") ||
      inpName.includes("ssn") || inpId.includes("ssn") ||
      inpName.includes("pin") || inpId.includes("pin") ||
      inpAuto.includes("current-password") || inpAuto.includes("new-password") ||
      inpAuto.includes("cc-")
    );
  }

  // Collect document, open shadow roots, and same-origin iframe documents as scan scopes.
  // Cross-origin iframes are skipped gracefully via try/catch.
  function collectScanScopes(root) {
    const scopes = [];
    function walk(scopeRoot, context) {
      scopes.push({ root: scopeRoot, ...context });
      try {
        const hosts = scopeRoot.querySelectorAll("*");
        for (const host of hosts) {
          if (host.shadowRoot) {
            walk(host.shadowRoot, { inShadow: true, inIframe: context.inIframe, sourceHost: context.sourceHost || host });
          }
        }
      } catch (_) {}
      try {
        const iframes = scopeRoot.querySelectorAll("iframe");
        for (const iframe of iframes) {
          try {
            const doc = iframe.contentDocument || (iframe.contentWindow && iframe.contentWindow.document);
            if (!doc) continue;
            const href = doc.location.href; // throws for cross-origin
            const origin = new URL(href).origin;
            if (origin === location.origin) {
              walk(doc, { inShadow: false, inIframe: true, sourceHost: context.sourceHost || iframe });
            }
          } catch (_) {
            // Cross-origin or inaccessible iframe — skip gracefully.
          }
        }
      } catch (_) {}
    }
    walk(root, { inShadow: false, inIframe: false, sourceHost: null });
    return scopes;
  }

  // Modal / overlay signal detection.
  function getModalSignals(el, style, zIndex, position, ariaModal) {
    const signals = [];
    if (position === "fixed" || position === "sticky") signals.push("position");
    if (zIndex >= 100) signals.push("z_index");
    if (el.getAttribute("role") === "dialog") signals.push("role_dialog");
    if (ariaModal === "true") signals.push("aria_modal");
    return signals;
  }

  // Backdrop dim percentage estimate for modal-like elements.
  function computeBackdropDim(el) {
    let maxAlpha = 0;
    const nodes = [el];
    for (let i = 0; i < nodes.length && i < 6; i++) {
      const node = nodes[i];
      if (node.nodeType !== 1) continue;
      try {
        const st = (node.ownerDocument.defaultView || window).getComputedStyle(node);
        const bg = st.backgroundColor || "";
        const m = bg.match(/rgba\([\d,\s]+,\s*([\d.]+)\s*\)/i);
        if (m) maxAlpha = Math.max(maxAlpha, parseFloat(m[1]));
        for (const child of node.children) {
          if (nodes.length < 10) nodes.push(child);
        }
      } catch (_) {}
    }
    return Math.round(maxAlpha * 100);
  }

  // Nearest heading / label ancestor text for context.
  function getParentHeading(el) {
    let cur = el.parentElement;
    let steps = 0;
    while (cur && steps++ < 8) {
      const tag = cur.tagName;
      if (tag === "H1" || tag === "H2" || tag === "H3" || tag === "H4" || tag === "H5" || tag === "H6" || tag === "LABEL") {
        const t = (cur.innerText || cur.textContent || "").trim();
        if (t) return t.slice(0, 120);
      }
      cur = cur.parentElement;
    }
    return null;
  }

  // Nearby price / timer span text within the element's container.
  function getNearbyContext(el) {
    let price = null;
    let timer = null;
    const container = el.closest("[role='dialog'], [aria-modal='true'], form, [class*='modal'], [class*='dialog'], [class*='card'], [class*='cookie'], [class*='consent']") || el.parentElement;
    if (!container) return { price: null, timer: null };
    try {
      const p = container.querySelector("span[class*='price'], [class*='price'] span, .price");
      if (p) price = scrubText((p.innerText || p.textContent || "").trim()).slice(0, 60);
      const t = container.querySelector("span[class*='timer'], [class*='countdown'], [class*='timer'] span");
      if (t) timer = scrubText((t.innerText || t.textContent || "").trim()).slice(0, 60);
    } catch (_) {}
    return { price, timer };
  }

  // CTA helpers for sibling pairing (primary vs secondary buttons).
  function isCTAElement(el) {
    const tag = el.tagName.toUpperCase();
    if (tag === "BUTTON" || tag === "A") return true;
    if (tag === "INPUT") {
      const t = (el.type || "").toLowerCase();
      return t === "submit" || t === "button";
    }
    return el.getAttribute("role") === "button";
  }

  function findCTAContainer(el) {
    return el.closest("[role='dialog'], [aria-modal='true'], form, [class*='modal'], [class*='dialog'], [class*='card'], [class*='cookie'], [class*='consent']");
  }

  function classifyCTARole(el, siblings) {
    const text = (el.text || "").toLowerCase();
    const primaryKw = /accept|agree|continue|ok|yes|buy|purchase|pay|subscribe|confirm|save|proceed|submit/i;
    const secondaryKw = /reject|decline|no thanks|close|cancel|skip|not now|dismiss/i;
    let score = 0;
    if (primaryKw.test(text)) score += 3;
    if (secondaryKw.test(text)) score -= 3;
    if (el.type === "submit") score += 2;
    if (el.contrast_ratio >= 4.5) score += 1;
    const area = el.width * el.height;
    if (siblings.length > 0) {
      const areas = siblings.map(s => s.width * s.height).concat([area]);
      areas.sort((a, b) => a - b);
      const med = areas[Math.floor(areas.length / 2)];
      if (area >= med) score += 1;
      else score -= 1;
    }
    if (score >= 2) return "primary";
    if (score <= -2) return "secondary";
    return null;
  }

  // Extract a single visible text block from a scoped root.
  function extractTextBlockFrom(el, root) {
    if (el.closest("code, pre, .syntaxhighlighter, .CodeMirror, script, style, noscript")) return null;
    const text = scrubText((el.innerText || el.textContent || "").trim());
    if (!text || text.length < 10 || text.length > 500) return null;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const style = (el.ownerDocument.defaultView || window).getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity) < 0.1) return null;
    return {
      selector: generateStableSelector(el, root),
      text: text.slice(0, 250),
      tag_name: el.tagName.toLowerCase(),
      context: el.parentElement ? el.parentElement.tagName.toLowerCase() : "body"
    };
  }

  // Extract a single visible interactive/structural element from a scoped root,
  // including shadow/iframe membership, modal signals, and sibling CTA pairing.
  function extractElementFrom(el, root, context) {
    const { inShadow = false, inIframe = false, sourceHost = null } = context;
    if (el.closest("code, pre, .syntaxhighlighter, .CodeMirror, .monaco-editor, script, style")) return null;
    const tag = el.tagName.toUpperCase();
    if (tag === "INPUT" || tag === "TEXTAREA") {
      if (isPrivateInput(el)) return null;
    }
    if (el.hasAttribute("data-private") || el.hasAttribute("data-sensitive")) return null;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const ownerWin = (el.ownerDocument && el.ownerDocument.defaultView) || window;
    const style = ownerWin.getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity) < 0.1) return null;
    const text = scrubText((el.innerText || el.textContent || "").trim());
    const fgRgb = parseRgb(style.color);
    const bgRaw = style.backgroundColor === "rgba(0, 0, 0, 0)" ? "rgb(255, 255, 255)" : style.backgroundColor;
    const bgRgb = parseRgb(bgRaw);
    const contrast = getContrast(fgRgb, bgRgb);
    const hasStrikethrough = el.tagName === "S" || el.tagName === "DEL" || el.tagName === "STRIKE" ||
      Boolean(el.closest("s, del, strike")) ||
      (style.textDecorationLine || style.textDecoration || "").includes("line-through");
    const zIndex = parseFloat(style.zIndex) || 0;
    const position = style.position || "";
    const ariaModal = el.getAttribute("aria-modal") || null;
    const titleAttr = el.getAttribute("title") || null;
    const parentHeading = getParentHeading(el);
    const { price: nearbyPrice, timer: nearbyTimer } = getNearbyContext(el);
    const modalSignals = getModalSignals(el, style, zIndex, position, ariaModal);
    const isModal = modalSignals.length > 0;
    const backdropDim = isModal ? computeBackdropDim(el) : 0;

    // Sibling CTA pairing within the same dialog / form / card container.
    let ctaGroupId = null;
    let ctaRole = null;
    let siblingCtAs = [];
    if (isCTAElement(el)) {
      const container = findCTAContainer(el);
      ctaGroupId = container ? generateStableSelector(container, document) : null;
      const sibs = [];
      try {
        const scope = container || el.parentElement;
        const all = scope.querySelectorAll("button, a, [role='button'], input[type='submit'], input[type='button']");
        for (const c of all) {
          if (c === el) continue;
          const crect = c.getBoundingClientRect();
          const cstyle = (c.ownerDocument && c.ownerDocument.defaultView || window).getComputedStyle(c);
          const cfrag = parseRgb(cstyle.color);
          const cbgRaw = cstyle.backgroundColor === "rgba(0, 0, 0, 0)" ? "rgb(255, 255, 255)" : cstyle.backgroundColor;
          const cbgRgb = parseRgb(cbgRaw);
          sibs.push({
            selector: generateStableSelector(c, document),
            text: scrubText((c.innerText || c.textContent || "").trim()).slice(0, 60),
            width: Math.round(crect.width),
            height: Math.round(crect.height),
            contrast_ratio: parseFloat(getContrast(cfrag, cbgRgb).toFixed(1)),
            role: c.getAttribute("role") || null
          });
        }
      } catch (_) {}
      ctaRole = classifyCTARole({ text, type: el.type, contrast_ratio: parseFloat(contrast.toFixed(1)), width: Math.round(rect.width), height: Math.round(rect.height) }, sibs);
      siblingCtAs = sibs;
    }

    return {
      selector: generateStableSelector(el, root),
      tag_name: el.tagName.toLowerCase(),
      text: text.slice(0, 200),
      type: el.type || null,
      checked: Boolean(el.checked),
      required: Boolean(el.required),
      role: el.getAttribute("role") || null,
      aria_label: el.getAttribute("aria-label") || null,
      aria_modal: ariaModal,
      title: titleAttr,
      class_name: el.className || null,
      width: Math.round(rect.width),
      height: Math.round(rect.height),
      font_size: parseFloat(style.fontSize) || 14,
      contrast_ratio: parseFloat(contrast.toFixed(1)),
      opacity: parseFloat(style.opacity) || 1.0,
      position,
      z_index: zIndex,
      background_color: bgRaw,
      has_strikethrough: hasStrikethrough,
      in_shadow_root: inShadow,
      in_iframe: inIframe,
      source_host: sourceHost ? generateStableSelector(sourceHost, document) : null,
      is_modal: isModal,
      modal_signals: modalSignals,
      backdrop_dim_pct: backdropDim,
      parent_heading: parentHeading,
      nearby_price: nearbyPrice,
      nearby_timer: nearbyTimer,
      cta_group_id: ctaGroupId,
      cta_role: ctaRole,
      sibling_ctas: siblingCtAs
    };
  }

  // Phase A: Extract visible textual blocks across document + shadow + same-origin iframe scopes.
  function extractPageTextBlocks() {
    const blocks = [];
    const maxTextBlocks = MAX_TEXT_BLOCKS;
    for (const scope of collectScanScopes(document)) {
      if (blocks.length >= maxTextBlocks) break;
      try {
        for (const el of scope.root.querySelectorAll(TEXT_SELECTORS)) {
          if (blocks.length >= maxTextBlocks) break;
          const b = extractTextBlockFrom(el, scope.root);
          if (b) blocks.push(b);
        }
      } catch (_) {}
    }
    return blocks;
  }

  // Phase B: Extract visible interactive & structural UI elements across document + shadow + same-origin iframe scopes.
  function extractVisibleElements() {
    const candidates = [];
    for (const scope of collectScanScopes(document)) {
      try {
        for (const el of scope.root.querySelectorAll(UI_SELECTORS)) {
          const e = extractElementFrom(el, scope.root, {
            inShadow: scope.inShadow,
            inIframe: scope.inIframe,
            sourceHost: scope.sourceHost
          });
          if (e) {
            const txt = (e.text || "").toLowerCase();
            const score = (e.width * e.height) + Math.min(200, txt.length) +
              (/(sponsored|limited|deal|off|%|only|left|bought|viewing|best seller|trending|accept all|manage preferences|auto-renew|free trial)/.test(txt) ? 5000 : 0);
            candidates.push({ e, score });
          }
        }
      } catch (_) {}
    }
    candidates.sort((a, b) => b.score - a.score);
    return candidates.slice(0, MAX_ELEMENTS).map(c => c.e);
  }

  // Deliver extraction results: send to backend, fallback to client-side rules, render, persist.
  function sendAnalysis(elements, textBlocks, mode, callback, extractionMs) {
    const scrollHeight = Math.max(document.body?.scrollHeight || 0, document.documentElement?.scrollHeight || 0);
    const payload = {
      origin: window.location.origin,
      title: document.title,
      elements: elements,
      text_blocks: textBlocks,
      mode: mode,
      metadata: {
        page_height_px: scrollHeight,
        elements_scanned: elements.length,
        text_blocks_scanned: textBlocks.length,
        dom_extraction_ms: extractionMs,
        is_full_page: true
      }
    };

    chrome.runtime.sendMessage({ type: "ANALYZE_DOM", payload, mode }, (response) => {
      const lastErr = chrome.runtime.lastError;
      isScanning = false;
      if (!lastErr && response && response.success && response.data) {
        currentFindings = response.data.findings || [];
        currentStages = response.data.stages || null;
        renderHighlights(currentFindings, true);
        persistTabFindings(currentFindings, currentStages);
        if (callback) {
          try { callback(response.data); } catch (_) {}
        }
      } else {
        // Fallback to local client-side detection if backend is unreachable
        console.info("[Ethical Eye] Running in-browser fallback rule detection...");
        currentFindings = runClientSideRules(elements);
        currentStages = {
          stage_1_text: {
            stage_name: "Textual Analysis",
            findings: currentFindings.filter(f => f.detector?.includes("text") || f.pattern_category === "confirmshaming" || f.pattern_category === "false_urgency"),
            findings_count: 0,
            model_used: "Client Rule Engine",
            duration_ms: 10
          },
          stage_2_ui: {
            stage_name: "UI & Ad Analysis",
            findings: currentFindings.filter(f => f.pattern_category === "misdirection" || f.pattern_category?.includes("sneaking") || f.pattern_category === "obstruction"),
            findings_count: 0,
            model_used: "Client DOM Heuristics",
            duration_ms: 10
          },
          stage_3_visual: {
            stage_name: "Visual Analysis",
            findings: currentFindings.filter(f => f.pattern_category === "price_comparison_prevention"),
            findings_count: 0,
            model_used: "Client Visual Filter",
            duration_ms: 0
          }
        };
        currentStages.stage_1_text.findings_count = currentStages.stage_1_text.findings.length;
        currentStages.stage_2_ui.findings_count = currentStages.stage_2_ui.findings.length;
        currentStages.stage_3_visual.findings_count = currentStages.stage_3_visual.findings.length;

        renderHighlights(currentFindings, true);
        persistTabFindings(currentFindings, currentStages);
        const fallbackData = {
          risk_score: Math.min(100, currentFindings.length * 20),
          findings_count: currentFindings.length,
          findings: currentFindings,
          stages: currentStages,
          explanation: `${currentFindings.length} pattern(s) flagged via local rules.`,
          page_scan_duration_ms: extractionMs
        };
        if (callback) try { callback(fallbackData); } catch (_) {}
      }
    });
  }

  // Execute full-page dual extraction scan (text blocks + UI elements) — synchronous baseline path.
  function scanPage(mode = "balanced", callback = null) {
    if (isScanning) {
      if (callback) callback({ status: "in_progress", findings: currentFindings, stages: currentStages });
      return;
    }
    isScanning = true;
    const t0 = performance.now();
    const textBlocks = extractPageTextBlocks();
    const elements = extractVisibleElements();
    const extractionMs = Math.round(performance.now() - t0);
    sendAnalysis(elements, textBlocks, mode, callback, extractionMs);
  }

  // Incremental scan: process up to MAX_ELEMENTS + MAX_TEXT_BLOCKS in SLICE_MS slices via
  // requestIdleCallback so heavy SPAs never freeze. Falls back to setTimeout chunking.
  function scanPageIncremental(mode = "balanced", callback = null) {
    if (isScanning) {
      if (callback) callback({ status: "in_progress", findings: currentFindings, stages: currentStages });
      return;
    }
    isScanning = true;
    const scopes = collectScanScopes(document);
    const elTasks = [];
    for (const scope of scopes) {
      if (elTasks.length >= MAX_ELEMENTS) break;
      try {
        for (const el of scope.root.querySelectorAll(UI_SELECTORS)) {
          elTasks.push({ el, root: scope.root, ctx: { inShadow: scope.inShadow, inIframe: scope.inIframe, sourceHost: scope.sourceHost } });
          if (elTasks.length >= MAX_ELEMENTS) break;
        }
      } catch (_) {}
    }
    const textTasks = [];
    for (const scope of scopes) {
      if (textTasks.length >= MAX_TEXT_BLOCKS) break;
      try {
        for (const el of scope.root.querySelectorAll(TEXT_SELECTORS)) {
          textTasks.push({ el, root: scope.root });
          if (textTasks.length >= MAX_TEXT_BLOCKS) break;
        }
      } catch (_) {}
    }
    const allTasks = elTasks.map(t => ({ type: "el", ...t })).concat(textTasks.map(t => ({ type: "text", ...t })));
    let taskIndex = 0;
    const elements = [];
    const textBlocks = [];
    const t0 = performance.now();

    function step(deadline) {
      const end = performance.now() + (deadline && typeof deadline.timeRemaining === "function" ? deadline.timeRemaining() : SLICE_MS);
      while (taskIndex < allTasks.length && performance.now() < end) {
        const task = allTasks[taskIndex++];
        if (task.type === "el") {
          const e = extractElementFrom(task.el, task.root, task.ctx);
          if (e) elements.push(e);
        } else {
          const b = extractTextBlockFrom(task.el, task.root);
          if (b) textBlocks.push(b);
        }
      }
      if (taskIndex < allTasks.length) {
        if (typeof requestIdleCallback === "function") {
          requestIdleCallback(step, { timeout: 500 });
        } else {
          setTimeout(step, 0);
        }
      } else {
        const extractionMs = Math.round(performance.now() - t0);
        sendAnalysis(elements, textBlocks, mode, callback, extractionMs);
      }
    }

    if (typeof requestIdleCallback === "function") {
      requestIdleCallback(step, { timeout: 500 });
    } else {
      setTimeout(step, 0);
    }
  }

  // In-browser fallback rule detector (active when local backend is unreachable)
  function runClientSideRules(elements) {
    const findings = [];
    const shamingRegex = /(no thanks[,.]? I (hate|don't want|prefer to pay full)|no[,.]? I want to pay more|no[,.]? I don't care|I'll risk it|skip savings)/i;
    const countdownRegex = /(\b\d{1,2}:\d{2}(:\d{2})?\b.*remaining|offer ends in \d+|expires in \d+ (minutes|seconds)|deal ends in \d+)/i;
    const scarcityRegex = /(only \b[1-9]\b (left|remaining) in stock|almost gone! only \d+ left|hurry, only \d+ items remaining)/i;
    const socialRegex = /(\b\d{1,4}\b (people|others) are viewing this|someone in [a-zA-Z\s]+ just (bought|booked)|booked \d+ times)/i;
    const marketingRegex = /(marketing|newsletter|promotions|offers|subscribe|partners|third[- ]party)/i;
    const adRegex = /(advertisement|sponsored|promoted stories|ads by google|taboola|outbrain|partner content)/i;

    elements.forEach((el, idx) => {
      const text = el.text || "";
      const cls = (el.class_name || "").toLowerCase();
      const aria = (el.aria_label || "").toLowerCase();

      // 1. Confirmshaming
      if (shamingRegex.test(text)) {
        findings.push({
          finding_id: `client_rule_shame_${idx}`,
          pattern_category: "confirmshaming",
          title: "Confirmshaming Language",
          description: "Decline option uses manipulative emotional phrasing to induce guilt.",
          evidence: [{ type: "text", value: text.slice(0, 90), source: "DOM_text" }],
          element_selector: el.selector,
          confidence: 0.90,
          severity: "high",
          detector: "client_fallback_rule",
          suggested_action: "Disregard emotional phrasing; opt out freely.",
          status: "detected"
        });
      }
      // 2. Countdown
      else if (countdownRegex.test(text) || /countdown|timer/i.test(cls)) {
        findings.push({
          finding_id: `client_rule_urgency_${idx}`,
          pattern_category: "false_urgency",
          title: "Artificial Countdown Timer",
          description: "An expiring offer timer creates urgency to accelerate purchase decision.",
          evidence: [{ type: "text", value: text.slice(0, 80), source: "DOM_timer" }],
          element_selector: el.selector,
          confidence: 0.85,
          severity: "medium",
          detector: "client_fallback_rule",
          suggested_action: "Verify if deadline is genuine or resets on refresh.",
          status: "detected"
        });
      }
      // 3. Scarcity
      else if (scarcityRegex.test(text)) {
        findings.push({
          finding_id: `client_rule_scarcity_${idx}`,
          pattern_category: "false_scarcity",
          title: "Low-Stock Claim",
          description: "Claims of critically low inventory push immediate action.",
          evidence: [{ type: "text", value: text.slice(0, 80), source: "DOM_text" }],
          element_selector: el.selector,
          confidence: 0.82,
          severity: "medium",
          detector: "client_fallback_rule",
          suggested_action: "Evaluate product value without feeling pressured by stated quantity.",
          status: "detected"
        });
      }
      // 4. Social proof
      else if (socialRegex.test(text)) {
        findings.push({
          finding_id: `client_rule_social_${idx}`,
          pattern_category: "social_proof",
          title: "Real-Time Activity Notification",
          description: "Popups claiming other users recently purchased or are currently viewing.",
          evidence: [{ type: "text", value: text.slice(0, 80), source: "DOM_text" }],
          element_selector: el.selector,
          confidence: 0.78,
          severity: "low",
          detector: "client_fallback_rule",
          suggested_action: "Be cautious; viewer notifications are often simulated.",
          status: "detected"
        });
      }
      // 5. Preselected checkbox
      else if (el.tag_name === "input" && el.type === "checkbox" && el.checked && !el.required && marketingRegex.test(text)) {
        findings.push({
          finding_id: `client_rule_checkbox_${idx}`,
          pattern_category: "sneaking_and_hidden_costs",
          title: "Preselected Marketing Checkbox",
          description: "Optional newsletter or marketing communication is checked by default.",
          evidence: [{ type: "dom_state", value: "checked=true, required=false", source: "DOM" }],
          element_selector: el.selector,
          confidence: 0.88,
          severity: "medium",
          detector: "client_fallback_rule",
          suggested_action: "Uncheck if you do not desire additional communications.",
          status: "detected"
        });
      }
      // 6. Obstruction (Roach motel cancellation barrier)
      else if (/(to cancel.*(call|phone|support line)|cancellation requires.*(phone|calling)|cannot be cancelled online|call 1-8\d{2})/i.test(text)) {
        findings.push({
          finding_id: `client_rule_obstruction_${idx}`,
          pattern_category: "obstruction",
          title: "Cancellation Obstruction (Roach Motel)",
          description: "Service forces offline phone calls or artificial friction to cancel.",
          evidence: [{ type: "text", value: text.slice(0, 90), source: "DOM_text" }],
          element_selector: el.selector,
          confidence: 0.92,
          severity: "high",
          detector: "client_fallback_rule",
          suggested_action: "Check consumer rights; online services often must offer online cancellation.",
          status: "detected"
        });
      }
      // 7. Disguised Ads / Sponsored links
      else if (adRegex.test(text) || adRegex.test(aria) || /(adsbygoogle|google_ads|ad-container|sponsored|native-ad)/i.test(cls)) {
        findings.push({
          finding_id: `client_rule_ad_${idx}`,
          pattern_category: "misdirection",
          title: "Disguised Ad / Sponsored Link",
          description: "Commercial advertisement or partner recommendation styled like organic website content.",
          evidence: [{ type: "ad_signal", value: text.slice(0, 80) || "Ad container", source: "DOM_ad" }],
          element_selector: el.selector,
          confidence: 0.88,
          severity: "medium",
          detector: "client_fallback_rule",
          suggested_action: "Be aware this links to an external third-party advertiser.",
          status: "detected"
        });
      }
      // 8. Visual Misdirection (Fake download or extreme contrast disparity)
      else if (/(download now \(ad\)|start download \(sponsored\)|fake download)/i.test(text) || /fake-download|banner-asymmetry/i.test(cls)) {
        findings.push({
          finding_id: `client_rule_misdirection_${idx}`,
          pattern_category: "misdirection",
          title: "Visual Misdirection / Disguised Action",
          description: "Element mimics authentic controls to misdirect attention to advertising or third-party links.",
          evidence: [{ type: "text", value: text.slice(0, 80), source: "DOM_text" }],
          element_selector: el.selector,
          confidence: 0.86,
          severity: "high",
          detector: "client_fallback_rule",
          suggested_action: "Ensure you are clicking authentic site controls, not advertisements.",
          status: "detected"
        });
      }
      // 9. Strikethrough Reference Pricing & Exaggerated Discounts
      else if (el.has_strikethrough || el.tag_name === "s" || el.tag_name === "del" || el.tag_name === "strike" || (/(?:₹|\$|€|£|¥)\s*[\d,]+.*(?:₹|\$|€|£|¥)\s*[\d,]+/i.test(text) && /(save|was|discount|off)/i.test(text))) {
        findings.push({
          finding_id: `client_rule_price_${idx}`,
          pattern_category: "price_comparison_prevention",
          title: "Deceptive Strikethrough Reference Pricing",
          description: "Crossed-out anchor price is paired with a highlighted discount to create an inflated perception of savings.",
          evidence: [{ type: "visual_styling", value: `strikethrough=true, text=${text.slice(0, 70)}`, source: "DOM_Price" }],
          element_selector: el.selector,
          confidence: 0.85,
          severity: "medium",
          detector: "client_fallback_rule",
          suggested_action: "Verify standard rates across competing platforms before assuming the discount is genuine.",
          status: "detected"
        });
      }
      // 10. Social Proof & Review Score Pressure
      else if (/(\b\d+,\d+\s+reviews\b.*very good|genius\b|in high demand|popular choice)/i.test(text) && (/badge|rating|review|genius|card/i.test(cls) || text.length < 90)) {
        findings.push({
          finding_id: `client_rule_social_badge_${idx}`,
          pattern_category: "social_proof",
          title: "Bandwagon Review & Activity Pressure",
          description: "Prominent review counts and popularity badges engineered to induce bandwagon bias.",
          evidence: [{ type: "text", value: text.slice(0, 70), source: "DOM_badge" }],
          element_selector: el.selector,
          confidence: 0.78,
          severity: "low",
          detector: "client_fallback_rule",
          suggested_action: "Evaluate product/hotel merits independently of popularity claims.",
          status: "detected"
        });
      }
    });

    return findings;
  }

  // In-page explanation modal displaying full multi-stage breakdown
  function showExplanationModal(finding, targetEl) {
    if (modalBackdropEl) {
      modalBackdropEl.remove();
      modalBackdropEl = null;
    }

    const sev = finding.severity || "medium";
    const stage = finding.stage || 1;
    const stageLabels = {
      1: "Stage 1: Textual NLP",
      2: "Stage 2: UI & Ad Engine",
      3: "Stage 3: Visual SLM"
    };
    const stageName = stageLabels[stage] || `Stage ${stage}`;
    const modelBadge = finding.model_provenance || finding.detector || "Model Fusion";

    const details = finding.explanation_details || {
      what_detected: (finding.evidence && finding.evidence[0] && finding.evidence[0].value) || targetEl?.innerText || finding.title || "Detected element",
      why_flagged: finding.description || "Flagged as potentially deceptive pattern.",
      category_definition: `Category: ${(finding.pattern_category || "dark_pattern").replace(/_/g, " ")}. Pattern engineered to steer user decisions.`,
      model_evidence: (finding.evidence || []).map(e => `${e.type}: ${e.value} (${e.source})`),
      consumer_advisory: finding.suggested_action || "Review carefully before proceeding."
    };

    const evidenceHtml = (details.model_evidence || [])
      .map(ev => `<div class="ee-evidence-pill"><strong>[Signal]</strong> ${escapeHtml(ev)}</div>`)
      .join("");

    const backdrop = document.createElement("div");
    backdrop.id = "ethical-eye-modal-backdrop";

    backdrop.innerHTML = `
      <div id="ethical-eye-modal" class="ee-modal-${sev}">
        <div class="ee-modal-header">
          <div class="ee-modal-badges">
            <span class="ee-pill ee-pill-${sev}">${escapeHtml(finding.pattern_category || "Dark Pattern").replace(/_/g, " ")}</span>
            <span class="ee-stage-badge">${stageName}</span>
            <span class="ee-confidence" style="margin-left:4px; font-weight:600; color:#94a3b8;">${Math.round((finding.confidence || 0.8) * 100)}% conf • ${escapeHtml(modelBadge)}</span>
          </div>
          <button class="ee-modal-close" id="ee-modal-close-btn" title="Close modal">&times;</button>
        </div>

        <h3 class="ee-modal-title">${escapeHtml(finding.title || "Potential Deceptive Pattern Detected")}</h3>

        <div class="ee-section">
          <div class="ee-section-lbl">What Was Detected</div>
          <div class="ee-detected-box">${escapeHtml(details.what_detected || targetEl?.innerText || "Deceptive element copy/UI structure")}</div>
        </div>

        <div class="ee-section">
          <div class="ee-section-lbl">Why It Was Flagged</div>
          <div class="ee-why-box">${escapeHtml(details.why_flagged || finding.description || "")}</div>
        </div>

        <div class="ee-section">
          <div class="ee-section-lbl">Pattern Taxonomy &amp; Definition</div>
          <div class="ee-def-box">${escapeHtml(details.category_definition || "")}</div>
        </div>

        ${evidenceHtml ? `
        <div class="ee-section">
          <div class="ee-section-lbl">Detection Evidence &amp; Model Provenance</div>
          <div class="ee-evidence-list">${evidenceHtml}</div>
        </div>` : ""}

        <div class="ee-section">
          <div class="ee-section-lbl">Consumer Protection Advisory</div>
          <div class="ee-advisory-box">🛡 ${escapeHtml(details.consumer_advisory || finding.suggested_action || "Exercise caution before proceeding.")}</div>
        </div>

        <div class="ee-modal-actions">
          <button class="ee-btn-secondary" id="ee-modal-dismiss-btn" data-id="${finding.finding_id}">Dismiss / False Positive</button>
          <button class="ee-btn-proceed" id="ee-modal-proceed-btn">Proceed Anyway</button>
        </div>
      </div>
    `;

    document.body.appendChild(backdrop);
    modalBackdropEl = backdrop;

    const closeModal = () => {
      if (modalBackdropEl) {
        modalBackdropEl.remove();
        modalBackdropEl = null;
      }
    };

    const closeBtn = document.getElementById("ee-modal-close-btn");
    if (closeBtn) closeBtn.addEventListener("click", closeModal);

    backdrop.addEventListener("click", (e) => {
      if (e.target === backdrop) closeModal();
    });

    const keyHandler = (e) => {
      if (e.key === "Escape") {
        closeModal();
        window.removeEventListener("keydown", keyHandler);
      }
    };
    window.addEventListener("keydown", keyHandler);

    const dismissBtn = document.getElementById("ee-modal-dismiss-btn");
    if (dismissBtn) {
      dismissBtn.addEventListener("click", (e) => {
        const fid = e.target.getAttribute("data-id");
        dismissFinding(fid, targetEl);
        closeModal();
      });
    }

    const proceedBtn = document.getElementById("ee-modal-proceed-btn");
    if (proceedBtn) {
      proceedBtn.addEventListener("click", () => {
        closeModal();
        if (targetEl && targetEl.__ee_click_handler) {
          targetEl.__ee_temporarily_unblocked = true;
          setTimeout(() => {
            delete targetEl.__ee_temporarily_unblocked;
          }, 3500);
        }
      });
    }
  }

  function dismissFinding(findingId, element) {
    chrome.runtime.sendMessage({
      type: "SUBMIT_FEEDBACK",
      payload: { finding_id: findingId, feedback_status: "false_positive" }
    });
    if (element) {
      if (element.__ee_click_handler) {
        element.removeEventListener("click", element.__ee_click_handler, true);
        delete element.__ee_click_handler;
      }
      element.classList.remove("ethical-eye-highlight", "ethical-eye-high", "ethical-eye-medium", "ethical-eye-low");
      const badge = element.querySelector(".ethical-eye-badge");
      if (badge) badge.remove();
      const tag = element.querySelector(".ethical-eye-tag");
      if (tag) tag.remove();
    }
  }

  // Clear all previous highlight classes, badges, tags, and interceptors
  function clearHighlights() {
    document.querySelectorAll(".ethical-eye-highlight").forEach(el => {
      if (el.__ee_click_handler) {
        el.removeEventListener("click", el.__ee_click_handler, true);
        delete el.__ee_click_handler;
      }
      delete el.__ee_temporarily_unblocked;
      el.classList.remove("ethical-eye-highlight", "ethical-eye-high", "ethical-eye-medium", "ethical-eye-low");
      const b = el.querySelector(".ethical-eye-badge");
      if (b) b.remove();
      const t = el.querySelector(".ethical-eye-tag");
      if (t) t.remove();
    });
    if (popoverEl) popoverEl.style.display = "none";
    if (modalBackdropEl) {
      modalBackdropEl.remove();
      modalBackdropEl = null;
    }
    const floating = document.getElementById("ethical-eye-floating-alerts");
    if (floating) floating.remove();
    const overlayHost = document.getElementById("ethical-eye-overlay-host");
    if (overlayHost && overlayHost.shadowRoot) {
      const style = overlayHost.shadowRoot.querySelector("style");
      overlayHost.shadowRoot.innerHTML = "";
      if (style) overlayHost.shadowRoot.appendChild(style);
    }
  }

  // Persist findings and stage breakdown in tab session storage
  function persistTabFindings(findings, stages = null) {
    try {
      if (Array.isArray(findings) && findings.length > 0) {
        sessionStorage.setItem("ethical_eye_persisted_findings", JSON.stringify(findings));
        if (stages) {
          sessionStorage.setItem("ethical_eye_persisted_stages", JSON.stringify(stages));
        }
        sessionStorage.setItem("ethical_eye_persisted_url", window.location.href);
      } else {
        sessionStorage.removeItem("ethical_eye_persisted_findings");
        sessionStorage.removeItem("ethical_eye_persisted_stages");
        sessionStorage.removeItem("ethical_eye_persisted_url");
      }
    } catch (_) {}
  }

  // Restore existing findings if navigating within the same tab on the same URL
  function restoreTabFindings() {
    try {
      const savedUrl = sessionStorage.getItem("ethical_eye_persisted_url");
      const savedData = sessionStorage.getItem("ethical_eye_persisted_findings");
      const savedStages = sessionStorage.getItem("ethical_eye_persisted_stages");
      if (savedUrl === window.location.href && savedData) {
        const parsed = JSON.parse(savedData);
        if (Array.isArray(parsed) && parsed.length > 0) {
          currentFindings = parsed;
          if (savedStages) {
            currentStages = JSON.parse(savedStages);
          }
          hasScanned = true;
          renderHighlights(currentFindings, false);
        }
      } else if (savedUrl && savedUrl !== window.location.href) {
        sessionStorage.removeItem("ethical_eye_persisted_findings");
        sessionStorage.removeItem("ethical_eye_persisted_stages");
        sessionStorage.removeItem("ethical_eye_persisted_url");
      }
    } catch (_) {}
  }

  // Render highlights with full click interception on detected elements
  function renderHighlights(findings, clearFirst = true) {
    if (clearFirst) {
      clearHighlights();
    }

    // Clean up any lingering floating alerts container from previous scans
    const lingeringAlerts = document.getElementById("ethical-eye-floating-alerts");
    if (lingeringAlerts) lingeringAlerts.remove();

    if (!highlightsVisible || !Array.isArray(findings)) return;

    findings.forEach(finding => {
      let el = null;
      if (finding.element_selector) {
        try {
          el = document.querySelector(finding.element_selector);
        } catch (_) {}
      }

      // Fallback matching by price or numerical tokens (e.g. ₹1,499, 4.3, 50%)
      if (!el) {
        const ev = (finding.evidence_text || finding.explanation_details?.what_detected || "").trim();
        const numMatches = ev.match(/\d[\d,.]*/g);
        if (numMatches && numMatches.length > 0) {
          const candidates = document.querySelectorAll("button, a, input, div, span, p, s, del, strike, [class*='price'], [class*='badge']");
          for (const cand of candidates) {
            if (cand.classList.contains("ethical-eye-tag") || cand.classList.contains("ethical-eye-badge") || cand.closest("#ethical-eye-modal-backdrop")) continue;
            const text = (cand.innerText || cand.textContent || "").trim();
            if (numMatches.some(num => num.length >= 2 && text.includes(num))) {
              if (!cand.classList.contains("ethical-eye-highlight")) {
                el = cand;
                break;
              }
            }
          }
        }
      }

      // Fallback matching by evidence text or what_detected
      if (!el) {
        const ev = (finding.evidence_text || finding.explanation_details?.what_detected || finding.explanation_details?.what_was_detected || "").trim();
        if (ev && ev.length >= 4) {
          const lowerEv = ev.toLowerCase();
          const candidates = document.querySelectorAll("button, a, input, div, span, p, h1, h2, h3, [role='button'], section");
          for (const cand of candidates) {
            if (cand.classList.contains("ethical-eye-tag") || cand.classList.contains("ethical-eye-badge") || cand.closest("#ethical-eye-modal-backdrop")) continue;
            const text = (cand.innerText || cand.textContent || "").toLowerCase().trim();
            if (text && (text.includes(lowerEv) || (lowerEv.length < 50 && text === lowerEv))) {
              if (!cand.classList.contains("ethical-eye-highlight")) {
                el = cand;
                break;
              }
            }
          }
        }
      }

      // Fallback matching by keywords from title or evidence (e.g. sarees, bangles, 70%, 149)
      if (!el) {
        const textToMatch = `${finding.title || ""} ${finding.evidence_text || ""}`.toLowerCase();
        const keywords = textToMatch.match(/[a-z0-9]{4,}/g) || [];
        if (keywords.length > 0) {
          const candidates = document.querySelectorAll("button, a, input, div, span, p");
          for (const cand of candidates) {
            if (cand.classList.contains("ethical-eye-tag") || cand.classList.contains("ethical-eye-badge") || cand.closest("#ethical-eye-modal-backdrop")) continue;
            const t = (cand.innerText || cand.textContent || "").toLowerCase();
            if (t.length > 0 && t.length < 200 && keywords.some(kw => t.includes(kw))) {
              if (!cand.classList.contains("ethical-eye-highlight")) {
                el = cand;
                break;
              }
            }
          }
        }
      }

      // Fallback matching by category-specific semantic selectors (with distributed assignment across items)
      if (!el) {
        const cat = (finding.pattern_category || "").toLowerCase();
        if (cat.includes("price") || cat.includes("strike") || cat.includes("comparison") || cat.includes("discount") || cat.includes("interference") || cat.includes("copy") || cat.includes("sneak")) {
          const list = document.querySelectorAll("s, del, strike, [class*='strike'], [class*='discount'], [class*='3I9_wc'], [class*='yKfJKb'], [class*='Nx9bqj'], [class*='_30jeq3'], [class*='_1AtVbE'], [class*='_2kHMtA'], [class*='_1fQZEK'], [class*='price'] s, [class*='price'] del, [class*='original-price'], a[class*='product'], div[class*='card']");
          for (const cand of list) {
            if (!cand.classList.contains("ethical-eye-highlight")) { el = cand; break; }
          }
          if (!el && list.length > 0) el = list[0];
        } else if (cat.includes("social") || cat.includes("activity") || cat.includes("counter") || cat.includes("proof")) {
          const list = document.querySelectorAll("[class*='rating'], [class*='review'], [class*='badge'], [class*='viewing'], [class*='bought'], [class*='_3LWZlK'], [class*='_2_R_DZ'], [class*='XQDdHH'], [class*='W5mR4e']");
          for (const cand of list) {
            if (!cand.classList.contains("ethical-eye-highlight")) { el = cand; break; }
          }
          if (!el && list.length > 0) el = list[0];
        } else if (cat.includes("urgency") || cat.includes("timer")) {
          el = document.querySelector("[class*='countdown'], [class*='timer'], [id*='timer'], [id*='countdown'], [class*='hurry']");
        } else if (cat.includes("preselected")) {
          el = document.querySelector("input[type='checkbox']:checked, input[type='radio']:checked");
        } else if (cat.includes("ad") || cat.includes("disguised")) {
          el = document.querySelector("ins.adsbygoogle, [class*='ad-container'], [class*='sponsored'], [class*='advertisement'], [id*='google_ads']");
        } else if (cat.includes("misleading") || cat.includes("button")) {
          el = document.querySelector("button[class*='buy'], button[class*='primary'], a[class*='buy'], [class*='action-btn']");
        }
      }

      // If no valid anchorable element in DOM, do NOT pollute webpage with floating alert stacks.
      // Findings remain accessible in popup and can be located on demand.
      if (!el) {
        return;
      }

      try {
        if (!clearFirst && el.classList.contains("ethical-eye-highlight")) return;

        const sev = finding.severity || "medium";
        el.classList.add("ethical-eye-highlight", `ethical-eye-${sev}`);
        if (finding.finding_id) {
          el.setAttribute("data-finding-id", finding.finding_id);
        }

        // Click interceptor: intercept clicks to prevent accidental navigation or dark pattern actions
        const clickInterceptor = (e) => {
          if (el.__ee_temporarily_unblocked) return;
          e.preventDefault();
          e.stopPropagation();
          e.stopImmediatePropagation();
          showExplanationModal(finding, el);
        };
        el.__ee_click_handler = clickInterceptor;
        el.addEventListener("click", clickInterceptor, true);

        // 1. Floating Pattern Tag
        const tag = document.createElement("span");
        tag.className = `ethical-eye-tag tag-${sev}`;
        const shortTitle = (finding.title || finding.pattern_category || "Dark Pattern").slice(0, 32);
        tag.textContent = `⚠ ${shortTitle}`;
        tag.addEventListener("click", (e) => {
          e.preventDefault();
          e.stopPropagation();
          showExplanationModal(finding, el);
        });
        el.appendChild(tag);

        // 2. Clickable Badge Indicator
        const badge = document.createElement("span");
        badge.className = `ethical-eye-badge badge-${sev}`;
        badge.innerHTML = "!";
        badge.title = `${finding.title} (Click for full explanation)`;
        badge.addEventListener("click", (e) => {
          e.preventDefault();
          e.stopPropagation();
          showExplanationModal(finding, el);
        });

        el.style.position = el.style.position === "static" || !el.style.position ? "relative" : el.style.position;
        el.appendChild(badge);

        const overlayHost = ensureOverlayHost();
        if (overlayHost && overlayHost.shadowRoot) {
          const marker = document.createElement("span");
          marker.className = "ee-highlight ee-badge";
          marker.setAttribute("data-ee-highlight", "true");
          marker.textContent = (finding.title || finding.pattern_category || "Dark Pattern").slice(0, 24);
          overlayHost.shadowRoot.appendChild(marker);
        }
      } catch (err) {
        console.warn("[Ethical Eye] Selector match error:", err);
      }
    });
  }

  let hasScanned = false;

  ensureOverlayHost();
  window.addEventListener("load", ensureOverlayHost);
  setTimeout(ensureOverlayHost, 1500);

  // Restore any persisted findings on initial load
  restoreTabFindings();

  // Debounced MutationObserver to maintain persistent highlights on dynamically loaded DOM elements
  let debounceTimer = null;
  const observer = new MutationObserver((mutations) => {
    if (!hasScanned || currentFindings.length === 0) return;
    let hasRelevantMutation = false;
    for (const m of mutations) {
      if (m.addedNodes.length > 0) {
        let isOurElement = false;
        for (const n of m.addedNodes) {
          if (n.nodeType === 1 && (n.classList?.contains("ethical-eye-tag") || n.classList?.contains("ethical-eye-badge") || n.id === "ethical-eye-modal-backdrop" || n.id === "ethical-eye-popover")) {
            isOurElement = true;
            break;
          }
        }
        if (!isOurElement) {
          hasRelevantMutation = true;
          break;
        }
      }
    }
    if (hasRelevantMutation) {
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(() => {
        renderHighlights(currentFindings, false);
      }, 500);
    }
  });

  observer.observe(document.body, { childList: true, subtree: true });

  // Listen for messages from popup and background service worker
  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    if (msg.type === "TRIGGER_SCAN") {
      hasScanned = true;
      clearHighlights();
      scanPageIncremental(msg.mode || "balanced", (data) => {
        try {
          sendResponse({ status: "completed", data: data });
        } catch (_) {}
      });
      return true; // Keep message channel open for async response
    } else if (msg.type === "RESET_AND_CLEAN_RELOAD") {
      clearHighlights();
      currentFindings = [];
      currentStages = null;
      hasScanned = false;
      try {
        sessionStorage.removeItem("ethical_eye_persisted_findings");
        sessionStorage.removeItem("ethical_eye_persisted_stages");
        sessionStorage.removeItem("ethical_eye_persisted_url");
      } catch (_) {}
      scanPageIncremental("balanced", (data) => {
        try {
          sendResponse({ status: "reset_completed", data: data });
        } catch (_) {}
      });
      return true;
    } else if (msg.type === "RENDER_HIGHLIGHTS") {
      if (Array.isArray(msg.findings)) {
        currentFindings = msg.findings;
        renderHighlights(currentFindings, true);
        persistTabFindings(currentFindings, currentStages);
        sendResponse({ status: "rendered", count: currentFindings.length });
      }
    } else if (msg.type === "TOGGLE_HIGHLIGHTS") {
      highlightsVisible = msg.visible;
      if (highlightsVisible) {
        renderHighlights(currentFindings, false);
      } else {
        clearHighlights();
      }
      sendResponse({ status: "toggled", visible: highlightsVisible });
    } else if (msg.type === "GET_PAGE_FINDINGS") {
      sendResponse({ findings: currentFindings, stages: currentStages, visible: highlightsVisible, hasScanned });
    } else if (msg.type === "GET_DOM_ELEMENTS") {
      const elements = extractVisibleElements();
      const text_blocks = extractPageTextBlocks();
      sendResponse({ elements, text_blocks });
    } else if (msg.type === "GET_PAGE_METRICS") {
      const doc = document.documentElement;
      sendResponse({
        scrollHeight: Math.max(doc.scrollHeight, (document.body ? document.body.scrollHeight : 0)),
        viewportHeight: window.innerHeight,
        viewportWidth: window.innerWidth,
        scrollY: window.scrollY
      });
    } else if (msg.type === "SCROLL_TO_POSITION") {
      window.scrollTo(0, msg.y || 0);
      sendResponse({ scrolled: true, scrollY: window.scrollY });
    } else if (msg.type === "SCROLL_TO_FINDING") {
      let targetEl = null;
      const finding = msg.finding || currentFindings.find(f => (f.finding_id && f.finding_id === msg.finding_id) || f.element_selector === msg.selector);

      // 1. Try finding by data-finding-id
      if (finding && finding.finding_id) {
        targetEl = document.querySelector(`[data-finding-id="${finding.finding_id}"]`);
      }

      // 2. Try finding by selector
      if (!targetEl && msg.selector) {
        try {
          targetEl = document.querySelector(msg.selector);
        } catch (_) {}
      }

      // 3. Try finding by price / numbers in evidence text
      if (!targetEl && finding) {
        const ev = (finding.evidence_text || finding.explanation_details?.what_detected || "").trim();
        const numMatches = ev.match(/\d[\d,.]*/g);
        if (numMatches && numMatches.length > 0) {
          const cands = document.querySelectorAll("button, a, input, div, span, p, s, del, strike, [class*='price'], [class*='badge']");
          for (const c of cands) {
            if (c.classList.contains("ethical-eye-tag") || c.classList.contains("ethical-eye-badge") || c.closest("#ethical-eye-modal-backdrop")) continue;
            const txt = (c.innerText || c.textContent || "").trim();
            if (numMatches.some(num => num.length >= 2 && txt.includes(num))) {
              targetEl = c;
              break;
            }
          }
        }
      }

      // 4. Try finding by evidence text substring
      if (!targetEl && finding) {
        const ev = (finding.evidence_text || finding.explanation_details?.what_detected || "").trim().toLowerCase();
        if (ev.length >= 4) {
          const cands = document.querySelectorAll("button, a, input, div, span, p, h1, h2, h3, section");
          for (const c of cands) {
            if (c.classList.contains("ethical-eye-tag") || c.classList.contains("ethical-eye-badge") || c.closest("#ethical-eye-modal-backdrop")) continue;
            const txt = (c.innerText || c.textContent || "").toLowerCase().trim();
            if (txt && (txt.includes(ev) || ev.includes(txt))) {
              targetEl = c;
              break;
            }
          }
        }
      }

      // 5. Try finding by keywords from title or evidence (e.g. sarees, bangles, 70%, 149)
      if (!targetEl && finding) {
        const textToMatch = `${finding.title || ""} ${finding.evidence_text || ""}`.toLowerCase();
        const keywords = textToMatch.match(/[a-z0-9]{4,}/g) || [];
        if (keywords.length > 0) {
          const cands = document.querySelectorAll("button, a, input, div, span, p");
          for (const c of cands) {
            if (c.classList.contains("ethical-eye-tag") || c.classList.contains("ethical-eye-badge") || c.closest("#ethical-eye-modal-backdrop")) continue;
            const t = (c.innerText || c.textContent || "").toLowerCase();
            if (t.length > 0 && t.length < 200 && keywords.some(kw => t.includes(kw))) {
              targetEl = c;
              break;
            }
          }
        }
      }

      // 6. Try finding by pattern category
      if (!targetEl && finding) {
        const cat = (finding.pattern_category || "").toLowerCase();
        if (cat.includes("price") || cat.includes("strike") || cat.includes("comparison") || cat.includes("discount") || cat.includes("interference") || cat.includes("copy") || cat.includes("sneak")) {
          targetEl = document.querySelector("s, del, strike, [class*='strike'], [class*='discount'], [class*='3I9_wc'], [class*='yKfJKb'], [class*='Nx9bqj'], [class*='_30jeq3'], [class*='_1AtVbE'], [class*='_2kHMtA'], [class*='_1fQZEK'], [class*='price'] s, [class*='price'] del, a[class*='product'], div[class*='card']");
        } else if (cat.includes("social") || cat.includes("activity") || cat.includes("counter") || cat.includes("proof")) {
          targetEl = document.querySelector("[class*='rating'], [class*='review'], [class*='badge'], [class*='viewing'], [class*='bought'], [class*='_3LWZlK'], [class*='_2_R_DZ'], [class*='XQDdHH'], [class*='W5mR4e']");
        } else if (cat.includes("urgency") || cat.includes("timer")) {
          targetEl = document.querySelector("[class*='countdown'], [class*='timer'], [id*='timer'], [id*='countdown'], [class*='hurry']");
        } else if (cat.includes("preselected")) {
          targetEl = document.querySelector("input[type='checkbox']:checked, input[type='radio']:checked");
        }
      }

      if (targetEl) {
        // Clear previous pulse effects
        document.querySelectorAll(".ethical-eye-targeted-pulse").forEach(p => p.classList.remove("ethical-eye-targeted-pulse"));

        targetEl.scrollIntoView({ behavior: "smooth", block: "center" });
        targetEl.classList.add("ethical-eye-targeted-pulse");

        setTimeout(() => {
          if (targetEl) targetEl.classList.remove("ethical-eye-targeted-pulse");
        }, 4000);

        if (finding) {
          showExplanationModal(finding, targetEl);
        }
        sendResponse({ status: "scrolled", found: true });
      } else {
        // If element is not in DOM, present explanation modal directly
        if (finding) {
          showExplanationModal(finding, null);
        }
        sendResponse({ status: "scrolled", found: false });
      }
    }
  });
  // MutationObserver for SPA route changes: re-scan when URL changes
  let mutationDebounce = null;
  let lastScanUrl = window.location.href;
  const spaObserver = new MutationObserver(() => {
    if (mutationDebounce) clearTimeout(mutationDebounce);
    mutationDebounce = setTimeout(() => {
      if (window.location.href !== lastScanUrl) {
        lastScanUrl = window.location.href;
        clearHighlights();
        if (typeof scanPage === "function") {
          scanPage("balanced", null);
        }
      }
    }, 500);
  });
  if (document.body) {
    spaObserver.observe(document.body, { childList: true, subtree: true });
  }

  // Header/footer hide/restore helpers
  let hiddenHeaders = [];
  let hiddenFooters = [];
  function hideHeadersFooters() {
    hiddenHeaders = [];
    hiddenFooters = [];
    document.querySelectorAll("header, [role='banner'], nav").forEach(h => {
      if (h.style.display !== "none") {
        h.__ee_prev_display = h.style.display;
        h.style.display = "none";
        hiddenHeaders.push(h);
      }
    });
    document.querySelectorAll("footer, [role='contentinfo']").forEach(f => {
      if (f.style.display !== "none") {
        f.__ee_prev_display = f.style.display;
        f.style.display = "none";
        hiddenFooters.push(f);
      }
    });
  }
  function restoreHeadersFooters() {
    hiddenHeaders.forEach(h => { h.style.display = h.__ee_prev_display || ""; delete h.__ee_prev_display; });
    hiddenFooters.forEach(f => { f.style.display = f.__ee_prev_display || ""; delete f.__ee_prev_display; });
    hiddenHeaders = [];
    hiddenFooters = [];
  }
  window.__ee_hideHeadersFooters = hideHeadersFooters;
  window.__ee_restoreHeadersFooters = restoreHeadersFooters;

  // Pulse animation CSS
  const pulseStyle = document.createElement("style");
  pulseStyle.textContent = ".ethical-eye-targeted-pulse{animation:ee-pulse 1.5s ease-in-out 3;outline:3px solid #38bdf8 !important;outline-offset:2px !important;box-shadow:0 0 20px rgba(56,189,248,0.6) !important;}@keyframes ee-pulse{0%,100%{transform:scale(1);box-shadow:0 0 20px rgba(56,189,248,0.6);}50%{transform:scale(1.02);box-shadow:0 0 40px rgba(56,189,248,0.9);}}";
  if (document.head) document.head.appendChild(pulseStyle);

})();
