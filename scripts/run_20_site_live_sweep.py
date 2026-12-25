import csv, json, time, urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright

def _json_loads(b):
    return json.loads(b)

ROOT = Path(__file__).resolve().parent.parent
EXT = str((ROOT / "extension").resolve())
OUT = ROOT / "datasets" / "evaluation" / "live_20_sites"
SCR = ROOT / "documentation" / "v3" / "live_20_sites" / "screenshots"
FE = ROOT / "documentation" / "v3" / "final_eval"
OUT.mkdir(parents=True, exist_ok=True)
SCR.mkdir(parents=True, exist_ok=True)
FE.mkdir(parents=True, exist_ok=True)

# 20-site matrix with accessible backups for bot-walled / CAPTCHA / 403 sites.
# Blocked attempts are recorded separately and never masqueraded as LIVE.
sites = [
 ("1","E-Commerce / Shopping","Amazon India","https://www.amazon.in/s?k=wireless+headphones"),
 ("2","E-Commerce / Shopping","Flipkart","https://www.flipkart.com/search?q=running+shoes"),
 ("3","E-Commerce / Shopping","Myntra","https://www.myntra.com/men-tshirts"),
 ("4","E-Commerce / Shopping","Ajio","https://www.ajio.com/search/?text=sneakers"),
 ("5","Travel & Booking","Booking.com","https://www.booking.com/searchresults.html?ss=Bengaluru"),
 ("6","Travel & Booking","Agoda","https://www.agoda.com"),
 ("7","Travel & Booking","Kayak","https://www.kayak.com"),
 ("8","Deals / Downloads","Target","https://www.target.com"),
 ("9","Deals / Downloads","Speedtest.net","https://www.speedtest.net"),
 ("10","Education & EdTech","edX","https://www.edx.org/search?q=python"),
 ("11","Education & EdTech","Simplilearn","https://www.simplilearn.com"),
 ("12","Education & EdTech","GeeksforGeeks","https://www.geeksforgeeks.org"),
 ("13","News & Media","The Guardian","https://www.theguardian.com/international"),
 ("14","News & Media","BBC News","https://www.bbc.com/news"),
 ("15","News & Media","TechCrunch","https://techcrunch.com"),
 ("16","SaaS / Finance Pricing","Adobe Creative Cloud Pricing","https://www.adobe.com/in/creativecloud/plans.html"),
 ("17","SaaS / Finance Pricing","Hostinger Web Hosting Pricing","https://www.hostinger.in/web-hosting"),
 ("18","Benign Control","Wikipedia","https://en.wikipedia.org/wiki/Dark_pattern"),
 ("19","Benign Control","MDN Web Docs","https://developer.mozilla.org/en-US/docs/Web/API"),
 ("20","Utility / Ad Clutter","Walmart","https://www.walmart.com/search?q=wireless+headphones"),
]

# Self-contained DOM extraction injected into the page context.
# Mirrors content.js extraction logic but runs directly in the page world.
DOM_EXTRACT_JS = """
(() => {
  const scrubText = (text) => {
    if (!text) return "";
    return String(text)
      .replace(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/gi, "[EMAIL]")
      .replace(/\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b/g, "[PHONE]")
      .replace(/\b\d{6}\b/g, "[OTP]")
      .replace(/\b\d{4}[-.\s]?\d{4}[-.\s]?\d{4}[-.\s]?\d{4}\b/g, "[CARD]")
      .replace(/[^\s]{0,20}(?:password|passwd|pwd)[^\s]{0,40}/gi, "[REDACTED]");
  };

  const isPrivateInput = (el) => {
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
  };

  const TEXT_SELECTORS = "p, h1, h2, h3, h4, h5, h6, label, blockquote, li, section, article, div[class*='notice'], div[class*='banner'], div[class*='cookie'], div[class*='terms'], div[class*='policy'], div[class*='pricing'], span[class*='disclaimer']";
  const UI_SELECTORS = "button, a, input, select, textarea, [role='button'], [role='checkbox'], div.countdown, div.timer, [class*='countdown'], [class*='banner'], [class*='modal'], [class*='dialog'], ins.adsbygoogle, [id*='google_ads'], [class*='ad-container'], [class*='advertisement'], [class*='sponsored'], [id*='sponsored'], [data-ad-slot], [class*='native-ad'], [class*='sponsor'], [aria-label*='advertisement'], s, del, strike, [class*='price'], [class*='discount'], [class*='badge'], [class*='tag'], [class*='rating'], [class*='review'], [class*='genius'], [class*='deal'], [class*='card'], [class*='property'], [data-testid*='price'], [data-testid*='property-card'], iframe[src*='doubleclick'], [id*='taboola'], [id*='outbrain'], [class*='criteo']";

  const MAX_ELEMENTS = 600;
  const MAX_TEXT_BLOCKS = 300;

  const blocks = [];
  const seen = new Set();
  for (const el of document.querySelectorAll(TEXT_SELECTORS)) {
    if (blocks.length >= MAX_TEXT_BLOCKS) break;
    if (el.closest("code, pre, .syntaxhighlighter, .CodeMirror, script, style, noscript")) continue;
    const text = scrubText((el.innerText || el.textContent || "").trim());
    if (!text || text.length < 10 || text.length > 500) continue;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) continue;
    const style = getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity) < 0.1) continue;
    const selKey = el.tagName + ":" + (el.id || "") + ":" + (el.className || "");
    if (seen.has(selKey)) continue;
    seen.add(selKey);
    blocks.push({
      selector: el.tagName.toLowerCase() + (el.id ? "#" + el.id : "") + (el.className ? "." + String(el.className || "").split(" ")[0] : ""),
      text: text.slice(0, 250),
      tag_name: el.tagName.toLowerCase(),
      context: el.parentElement ? el.parentElement.tagName.toLowerCase() : "body"
    });
  }

  const elements = [];
  const elSeen = new Set();
  for (const el of document.querySelectorAll(UI_SELECTORS)) {
    if (elements.length >= MAX_ELEMENTS) break;
    if (el.closest("code, pre, .syntaxhighlighter, .CodeMirror, .monaco-editor, script, style")) continue;
    const tag = el.tagName.toUpperCase();
    if (tag === "INPUT" || tag === "TEXTAREA") {
      if (isPrivateInput(el)) continue;
    }
    if (el.hasAttribute("data-private") || el.hasAttribute("data-sensitive")) continue;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) continue;
    const style = getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity) < 0.1) continue;
    const text = scrubText((el.innerText || el.textContent || "").trim());
    const fgRgb = style.color.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/i);
    const bgRaw = style.backgroundColor === "rgba(0, 0, 0, 0)" ? "rgb(255, 255, 255)" : style.backgroundColor;
    const bgRgb = bgRaw.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/i);
    const contrast = fgRgb && bgRgb
      ? (() => {
          const lum = (c) => {
            const v = c.map(x => { x = x / 255; return x <= 0.03928 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4); });
            return v[0] * 0.2126 + v[1] * 0.7152 + v[2] * 0.0722;
          };
          const l1 = lum(fgRgb.slice(1).map(Number));
          const l2 = lum(bgRgb.slice(1).map(Number));
          const b = Math.max(l1, l2);
          const d = Math.min(l1, l2);
          return Math.round(((b + 0.05) / (d + 0.05)) * 10) / 10;
        })()
      : 0;
    const hasStrikethrough = el.tagName === "S" || el.tagName === "DEL" || el.tagName === "STRIKE" ||
      Boolean(el.closest("s, del, strike")) ||
      (style.textDecorationLine || style.textDecoration || "").includes("line-through");
    const elKey = el.tagName + ":" + rect.left + ":" + rect.top;
    if (elSeen.has(elKey)) continue;
    elSeen.add(elKey);
    elements.push({
      selector: el.tagName.toLowerCase() + (el.id ? "#" + el.id : "") + (el.className ? "." + String(el.className || "").split(" ")[0] : ""),
      tag_name: el.tagName.toLowerCase(),
      text: text.slice(0, 200),
      type: el.type || null,
      checked: Boolean(el.checked),
      required: Boolean(el.required),
      role: el.getAttribute("role") || null,
      aria_label: el.getAttribute("aria-label") || null,
      class_name: el.className || null,
      width: Math.round(rect.width),
      height: Math.round(rect.height),
      font_size: parseFloat(style.fontSize) || 14,
      contrast_ratio: contrast,
      opacity: parseFloat(style.opacity) || 1.0,
      position: style.position || "",
      z_index: parseFloat(style.zIndex) || 0,
      background_color: bgRaw,
      has_strikethrough: hasStrikethrough,
      in_shadow_root: false,
      in_iframe: false,
      source_host: null,
      is_modal: false,
      modal_signals: [],
      backdrop_dim_pct: 0,
      parent_heading: null,
      nearby_price: null,
      nearby_timer: null,
      cta_group_id: null,
      cta_role: null,
      sibling_ctas: []
    });
  }

  return { elements, text_blocks: blocks };
})
"""

rows = []
with sync_playwright() as p:
    ctx = p.chromium.launch_persistent_context(
        user_data_dir=str(ROOT / ".tmp_ee_profile"),
        headless=False,
        viewport={"width": 1366, "height": 900},
        locale="en-IN",
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        args=[f"--disable-extensions-except={EXT}", f"--load-extension={EXT}", "--disable-blink-features=AutomationControlled"],
    )
    page = ctx.new_page()
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    for idx, cls, name, url in sites:
        t0 = time.time()
        page_load_ms = None
        dom_extract_ms = None
        screenshot_capture_ms = None
        status = "BLOCKED"
        http_status = ""
        host_count = 0
        shadow_count = 0
        elements_count = 0
        findings = []
        stages = None
        risk_score = None
        console = []
        backend_rules_ms = None
        backend_text_ms = None
        backend_ui_ms = None
        backend_opencv_ms = None
        backend_yolo_ms = None
        backend_total_ms = None
        yolo_detections = None
        opencv_signals = None
        try:
            nav_t0 = time.time()
            resp = page.goto(url, timeout=45000, wait_until="domcontentloaded")
            page.wait_for_timeout(4000)
            page.mouse.wheel(0, 1500)
            page.wait_for_timeout(1500)
            page_load_ms = round((time.time() - nav_t0) * 1000, 2)
            http_status = resp.status if resp else ""
            if http_status and http_status not in (200,):
                status = f"BLOCKED: HTTP {http_status}"
            else:
                # Extract DOM directly in page context
                ext_t0 = time.time()
                domres = page.evaluate(DOM_EXTRACT_JS)
                dom_extract_ms = round((time.time() - ext_t0) * 1000, 2)
                if domres:
                    elements_count = len(domres.get("elements", []) or [])
                    payload = {
                        "origin": page.url,
                        "title": page.title(),
                        "elements": domres.get("elements", []),
                        "text_blocks": domres.get("text_blocks", []),
                        "mode": "balanced",
                        "metadata": {
                            "elements_scanned": len(domres.get("elements", [])),
                            "text_blocks_scanned": len(domres.get("text_blocks", [])),
                            "is_full_page": True
                        }
                    }
                    try:
                        be_t0 = time.time()
                        req = urllib.request.Request(
                            "http://127.0.0.1:8000/api/v1/scan",
                            data=json.dumps(payload).encode(),
                            headers={"Content-Type": "application/json"}
                        )
                        with urllib.request.urlopen(req, timeout=60) as resp:
                            data = _json_loads(resp.read())
                        backend_total_ms = round((time.time() - be_t0) * 1000, 2)
                        findings = data.get("findings", []) or []
                        stages = data.get("stages") or {}
                        risk_score = data.get("risk_score")
                        multimodal = data.get("multimodal_report") or {}
                        opencv_signals = multimodal.get("opencv_signals")
                        yolo_detections = multimodal.get("yolo_detections", "FALLBACK_NO_WEIGHTS")
                        stage_latencies = {
                            k: (v or {}).get("latency_ms") for k, v in stages.items()
                        }
                        backend_text_ms = stage_latencies.get("stage_1_text")
                        s2 = stages.get("stage_2_ui", {}) if stages else {}
                        backend_rules_ms = s2.get("rules_ms")
                        backend_ui_ms = s2.get("ui_ms")
                        backend_opencv_ms = stage_latencies.get("stage_3_visual")
                    except Exception as e:
                        print("BACKEND ERR", name, e)
                host_count = page.locator("#ethical-eye-overlay-host").count()
                shadow_count = page.evaluate("""() => {
                  const host = document.querySelector('#ethical-eye-overlay-host');
                  return host && host.shadowRoot ? host.shadowRoot.querySelectorAll('[data-ee-highlight], .ee-highlight, .ee-badge').length : 0;
                }""")
                status = "LIVE"
        except Exception as e:
            status = f"BLOCKED: {str(e)[:140]}"
        console = list(errors)
        errors.clear()

        shot = SCR / f"{idx}_{name.replace(' ', '_')}.jpg"
        sc_t0 = time.time()
        try:
            page.screenshot(path=str(shot), type="jpeg", quality=70)
        except Exception:
            pass
        screenshot_capture_ms = round((time.time() - sc_t0) * 1000, 2)

        s1 = stages.get("stage_1_text", {}) if stages else {}
        s2 = stages.get("stage_2_ui", {}) if stages else {}
        s3 = stages.get("stage_3_visual", {}) if stages else {}
        rules_findings = len([f for f in (s2.get("findings") or []) if "Rule" in (f.get("detector") or "")])
        text_findings = len(s1.get("findings") or [])
        ui_findings = len([f for f in (s2.get("findings") or []) if "UI" in (f.get("detector") or "") or "GBDT" in (f.get("detector") or "")])
        opencv_findings = len(s3.get("findings") or [])

        top_findings = []
        for f in (findings or [])[:5]:
            modalities = []
            det = f.get("detector", "") or ""
            if "Text" in det or "NLP" in det: modalities.append("text_nlp")
            if "Rule" in det: modalities.append("dom_rules")
            if "UI" in det or "GBDT" in det: modalities.append("ui_gbdt")
            if "OpenCV" in det or "visual" in det.lower(): modalities.append("opencv")
            if "Qwen" in det or "multimodal" in det.lower(): modalities.append("qwen_vl")
            top_findings.append({
                "finding_id": f.get("finding_id"),
                "pattern_category": f.get("pattern_category"),
                "pattern_subtype": f.get("pattern_subtype"),
                "title": f.get("title"),
                "description": f.get("description"),
                "severity": f.get("severity"),
                "confidence": f.get("confidence"),
                "evidence_text": (f.get("evidence", [{}])[0].get("value", "") if f.get("evidence") else ""),
                "element_selector": f.get("element_selector"),
                "contributing_modalities": modalities or ["unknown"],
                "status": f.get("status", "detected"),
            })

        record = {
            "index": idx, "class": cls, "site": name, "url": url, "status": status,
            "http_status": http_status, "host_count": host_count, "shadow_count": shadow_count,
            "elements": elements_count, "findings": len(findings),
            "risk_score": risk_score,
            "rules_findings": rules_findings, "text_findings": text_findings,
            "ui_findings": ui_findings, "opencv_findings": opencv_findings,
            "yolo_detections": yolo_detections, "opencv_signals": opencv_signals,
            "top_findings": top_findings,
            "timings_ms": {
                "page_load_ms": page_load_ms,
                "dom_extract_ms": dom_extract_ms,
                "screenshot_capture_ms": screenshot_capture_ms,
                "backend_rules_ms": backend_rules_ms,
                "backend_text_ms": backend_text_ms,
                "backend_ui_ms": backend_ui_ms,
                "backend_opencv_ms": backend_opencv_ms,
                "backend_yolo_ms": None,
                "backend_total_ms": backend_total_ms,
            },
            "stage_latencies": {
                "stage1_ms": s1.get("latency_ms"), "stage2_ms": s2.get("latency_ms"), "stage3_ms": s3.get("latency_ms")
            },
            "console_errors": console,
            "screenshot": str(shot), "duration_ms": round((time.time() - t0) * 1000, 2),
            "findings_list": findings, "stages": stages
        }
        rows.append(record)
        (OUT / f"{idx}_{name.replace(' ', '_')}.json").write_text(json.dumps(record, indent=2, default=str))
        print(idx, name, status, "http", http_status, "host", host_count, "shadow", shadow_count, "elements", elements_count, "findings", len(findings), "risk", risk_score)
    ctx.close()

# Separate LIVE and blocked
live_rows = [r for r in rows if r["status"] == "LIVE"]
blocked_rows = [r for r in rows if r["status"] != "LIVE"]

# CSV summary
csv_path = ROOT / "documentation" / "v3" / "live_20_sites_metrics.csv"
with csv_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["index", "class", "site", "url", "status", "http_status", "host_count", "shadow_count", "elements", "findings", "risk_score", "rules_findings", "text_findings", "ui_findings", "opencv_findings", "page_load_ms", "dom_extract_ms", "backend_total_ms", "duration_ms", "screenshot", "console_errors"])
    for r in rows:
        t = r.get("timings_ms") or {}
        w.writerow([r["index"], r["class"], r["site"], r["url"], r["status"], r["http_status"], r["host_count"], r["shadow_count"], r["elements"], r["findings"], r["risk_score"], r["rules_findings"], r["text_findings"], r["ui_findings"], r["opencv_findings"], t.get("page_load_ms"), t.get("dom_extract_ms"), t.get("backend_total_ms"), r["duration_ms"], r["screenshot"], "; ".join(r["console_errors"])])
print("WROTE", csv_path)

# Detailed CSV
detailed_csv = FE / "live_20_sites_detailed.csv"
with detailed_csv.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["index", "class", "site", "url", "status", "http_status", "host_count", "shadow_count", "elements", "findings", "risk_score", "rules_findings", "text_findings", "ui_findings", "opencv_findings", "yolo_detections", "page_load_ms", "dom_extract_ms", "screenshot_capture_ms", "backend_rules_ms", "backend_text_ms", "backend_ui_ms", "backend_total_ms", "top_findings_count", "duration_ms"])
    for r in rows:
        t = r.get("timings_ms") or {}
        w.writerow([r["index"], r["class"], r["site"], r["url"], r["status"], r["http_status"], r["host_count"], r["shadow_count"], r["elements"], r["findings"], r["risk_score"], r["rules_findings"], r["text_findings"], r["ui_findings"], r["opencv_findings"], r["yolo_detections"], t.get("page_load_ms"), t.get("dom_extract_ms"), t.get("screenshot_capture_ms"), t.get("backend_rules_ms"), t.get("backend_text_ms"), t.get("backend_ui_ms"), t.get("backend_total_ms"), len(r["top_findings"]), r["duration_ms"]])
print("WROTE", detailed_csv)

# Blocked attempts CSV
blocked_csv = FE / "blocked_attempts.csv"
with blocked_csv.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["index", "class", "site", "url", "status", "http_status", "reason"])
    for r in blocked_rows:
        w.writerow([r["index"], r["class"], r["site"], r["url"], r["status"], r["http_status"], r["status"]])
print("WROTE", blocked_csv)

print(f"SUMMARY: {len(live_rows)} LIVE, {len(blocked_rows)} BLOCKED")
