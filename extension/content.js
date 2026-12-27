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

  function escapeHtml(str) {
    if (!str) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  // Utility to generate unique selector
  function getSelector(el) {
    if (!el || el.nodeType !== 1) return "";
    if (el.id) return `#${CSS.escape(el.id)}`;
    let path = [];
    while (el && el.nodeType === 1) {
      let selector = el.nodeName.toLowerCase();
      if (el.className && typeof el.className === "string") {
        const classes = el.className.trim().split(/\s+/).filter(c => !c.startsWith("ethical-eye"));
        if (classes.length > 0) selector += `.${CSS.escape(classes[0])}`;
      }
      let sibling = el;
      let nth = 1;
      while ((sibling = sibling.previousElementSibling)) {
        if (sibling.nodeName.toLowerCase() === el.nodeName.toLowerCase()) nth++;
      }
      if (nth > 1) selector += `:nth-of-type(${nth})`;
      path.unshift(selector);
      el = el.parentElement;
      if (el && (el.tagName === "BODY" || el.tagName === "HTML")) break;
    }
    return path.join(" > ");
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

  // Phase A: Extract visible textual blocks from across the entire document
  function extractPageTextBlocks() {
    const textNodes = document.querySelectorAll(
      "p, h1, h2, h3, h4, h5, h6, label, blockquote, li, section, article, div[class*='notice'], div[class*='banner'], div[class*='cookie'], div[class*='terms'], div[class*='policy'], div[class*='pricing'], span[class*='disclaimer']"
    );
    const blocks = [];
    const maxTextBlocks = 300;

    for (const el of textNodes) {
      if (blocks.length >= maxTextBlocks) break;
      if (el.closest("code, pre, .syntaxhighlighter, .CodeMirror, script, style, noscript")) continue;
      
      const text = (el.innerText || el.textContent || "").trim();
      if (!text || text.length < 10 || text.length > 500) continue;

      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) continue;
      const style = window.getComputedStyle(el);
      if (style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity) < 0.1) continue;

      blocks.push({
        selector: getSelector(el),
        text: text.slice(0, 250),
        tag_name: el.tagName.toLowerCase(),
        context: el.parentElement ? el.parentElement.tagName.toLowerCase() : "body"
      });
    }
    return blocks;
  }

  // Phase B: Extract visible interactive & structural UI elements across full scrollHeight (up to 600 elements)
  function extractVisibleElements() {
    const candidates = document.querySelectorAll(
      "button, a, input, select, textarea, [role='button'], [role='checkbox'], div.countdown, div.timer, [class*='countdown'], [class*='banner'], [class*='modal'], [class*='dialog'], ins.adsbygoogle, [id*='google_ads'], [class*='ad-container'], [class*='advertisement'], [class*='sponsored'], [id*='sponsored'], [data-ad-slot], [class*='native-ad'], [class*='sponsor'], [aria-label*='advertisement'], s, del, strike, [class*='price'], [class*='discount'], [class*='badge'], [class*='tag'], [class*='rating'], [class*='review'], [class*='genius'], [class*='deal'], [class*='card'], [class*='property'], [data-testid*='price'], [data-testid*='property-card'], iframe[src*='doubleclick'], [id*='taboola'], [id*='outbrain'], [class*='criteo']"
    );

    const elements = [];
    const maxElements = 600; // Expanded to cover full document from header to footer

    for (const el of candidates) {
      if (elements.length >= maxElements) break;

      if (el.closest("code, pre, .syntaxhighlighter, .CodeMirror, .monaco-editor, script, style")) {
        continue;
      }

      // Safeguard against private/sensitive inputs
      const tag = el.tagName.toUpperCase();
      if (tag === "INPUT" || tag === "TEXTAREA") {
        const inpType = (el.type || "").toLowerCase();
        const inpName = (el.name || "").toLowerCase();
        const inpId = (el.id || "").toLowerCase();
        const inpAuto = (el.autocomplete || "").toLowerCase();
        if (
          inpType === "password" || inpType === "hidden" ||
          inpName.includes("card") || inpId.includes("card") ||
          inpName.includes("cvv") || inpId.includes("cvv") ||
          inpName.includes("pass") || inpId.includes("pass") ||
          inpName.includes("ssn") || inpId.includes("ssn") ||
          inpName.includes("pin") || inpId.includes("pin") ||
          inpAuto.includes("current-password") || inpAuto.includes("new-password") ||
          inpAuto.includes("cc-")
        ) {
          continue;
        }
      }
      if (el.hasAttribute("data-private") || el.hasAttribute("data-sensitive")) {
        continue;
      }

      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) {
        continue;
      }

      const style = window.getComputedStyle(el);
      if (style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity) < 0.1) {
        continue;
      }

      const text = (el.innerText || el.textContent || "").trim();
      const fgRgb = parseRgb(style.color);
      const bgRgb = parseRgb(style.backgroundColor === "rgba(0, 0, 0, 0)" ? "rgb(255, 255, 255)" : style.backgroundColor);
      const contrast = getContrast(fgRgb, bgRgb);

      const hasStrikethrough = el.tagName === "S" || el.tagName === "DEL" || el.tagName === "STRIKE" ||
        Boolean(el.closest("s, del, strike")) ||
        (style.textDecorationLine || style.textDecoration || "").includes("line-through");

      elements.push({
        selector: getSelector(el),
        tag_name: el.tagName.toLowerCase(),
        text: text.slice(0, 200),
        type: el.type || null,
        checked: Boolean(el.checked),
        required: Boolean(el.required),
        role: el.getAttribute("role") || null,
        aria_label: el.getAttribute("aria-label") || null,
        class_name: typeof el.className === "string" ? (el.className || null) : (el.getAttribute("class") || null),
        width: Math.round(rect.width),
        height: Math.round(rect.height),
        font_size: parseFloat(style.fontSize) || 14,
        contrast_ratio: parseFloat(contrast.toFixed(1)),
        opacity: parseFloat(style.opacity) || 1.0,
        has_strikethrough: hasStrikethrough
      });
    }

    return elements;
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
    const stage = finding.stage || "stage_1_text";
    const stageLabels = {
      1: "Stage 1: Textual NLP",
      2: "Stage 2: UI & Ad Engine",
      3: "Stage 3: Visual SLM",
      stage_1_text: "Stage 1: Textual NLP",
      stage_2_ui: "Stage 2: UI & Ad Engine",
      stage_3_visual: "Stage 3: Visual SLM"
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
    const detectedText = details.what_was_detected || details.what_detected || targetEl?.innerText || "Deceptive element copy/UI structure";
    const advisoryText = details.consumer_action || details.consumer_advisory || finding.suggested_action || "Exercise caution before proceeding.";
    const evidenceItems = details.model_evidence || (finding.evidence || []).map(e => `${e.type}: ${e.value} (${e.source})`);

    const evidenceHtml = evidenceItems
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
          <div class="ee-detected-box">${escapeHtml(detectedText)}</div>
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
          <div class="ee-advisory-box">🛡 ${escapeHtml(advisoryText)}</div>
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
      if ("__ee_prev_position" in el) {
        el.style.position = el.__ee_prev_position;
        delete el.__ee_prev_position;
      }
      delete el.__ee_temporarily_unblocked;
      el.classList.remove("ethical-eye-highlight", "ethical-eye-high", "ethical-eye-medium", "ethical-eye-low");
      el.removeAttribute("data-finding-id");
    });
    document.querySelectorAll(".ethical-eye-badge, .ethical-eye-tag").forEach(n => n.remove());
    if (popoverEl) popoverEl.style.display = "none";
    if (modalBackdropEl) {
      modalBackdropEl.remove();
      modalBackdropEl = null;
    }
    const floating = document.getElementById("ethical-eye-floating-alerts");
    if (floating) floating.remove();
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
        if (el.classList.contains("ethical-eye-highlight")) return;

        // Void/replaced elements (input, select, textarea, img) cannot render child tags/badges;
        // anchor the visual container to their label or parentElement when available.
        const isVoidElement = ["INPUT", "SELECT", "TEXTAREA", "IMG"].includes(el.tagName);
        const anchorEl = isVoidElement ? (el.closest("label") || el.parentElement || el) : el;

        const sev = finding.severity || "medium";
        el.classList.add("ethical-eye-highlight", `ethical-eye-${sev}`);
        if (finding.finding_id) {
          el.setAttribute("data-finding-id", finding.finding_id);
        }

        // Only intercept clicks on high-severity elements; medium/low remain usable with clickable tag & badge
        if (sev === "high") {
          const clickInterceptor = (e) => {
            if (el.__ee_temporarily_unblocked) return;
            e.preventDefault();
            e.stopPropagation();
            e.stopImmediatePropagation();
            showExplanationModal(finding, el);
          };
          el.__ee_click_handler = clickInterceptor;
          el.addEventListener("click", clickInterceptor, true);
        }

        if (!anchorEl.querySelector(":scope > .ethical-eye-tag")) {
          const computedPos = window.getComputedStyle(anchorEl).position;
          if (computedPos === "static") {
            anchorEl.__ee_prev_position = anchorEl.style.position;
            anchorEl.style.position = "relative";
          }

          const rect = anchorEl.getBoundingClientRect();
          const nearTop = rect.top < 28;

          // 1. Clickable Pattern Tag
          const tag = document.createElement("span");
          tag.className = `ethical-eye-tag tag-${sev}${nearTop ? " ethical-eye-tag-inside" : ""}`;
          const shortTitle = (finding.title || finding.pattern_category || "Dark Pattern").slice(0, 32);
          tag.textContent = `⚠ ${shortTitle}`;
          tag.title = "Click for explanation & details";
          tag.addEventListener("click", (e) => {
            e.preventDefault();
            e.stopPropagation();
            showExplanationModal(finding, el);
          });
          anchorEl.appendChild(tag);

          // 2. Clickable Badge Indicator
          const badge = document.createElement("span");
          badge.className = `ethical-eye-badge badge-${sev}${nearTop ? " ethical-eye-badge-inside" : ""}`;
          badge.innerHTML = "!";
          badge.title = `${finding.title} (Click for full explanation)`;
          badge.addEventListener("click", (e) => {
            e.preventDefault();
            e.stopPropagation();
            showExplanationModal(finding, el);
          });
          anchorEl.appendChild(badge);
        }
      } catch (err) {
        console.warn("[Ethical Eye] Selector match error:", err);
      }
    });
  }

  // Execute full-page dual extraction scan (text blocks + UI elements)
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
        if (callback) callback(fallbackData);
      }
    });
  }

  let hasScanned = false;

  // On page load / refresh, clear any stale persisted highlights so the page starts clean
  try {
    sessionStorage.removeItem("ethical_eye_persisted_findings");
    sessionStorage.removeItem("ethical_eye_persisted_stages");
    sessionStorage.removeItem("ethical_eye_persisted_url");
  } catch (_) {}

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
      scanPage(msg.mode || "balanced", (data) => {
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
      try {
        sendResponse({ status: "reset_completed" });
      } catch (_) {}
      return false;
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
})();
