import json
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
EXT = str((ROOT / "extension").resolve())
URL = "https://www.amazon.in/s?k=wireless+headphones"

GET_DOM_JS = r"""
() => {
  const MAX_ELEMENTS = 600;
  const UI_SELECTORS = "button, a, input, select, textarea, [role='button'], [role='checkbox'], div.countdown, div.timer, [class*='countdown'], [class*='banner'], [class*='modal'], [class*='dialog'], ins.adsbygoogle, [id*='google_ads'], [class*='ad-container'], [class*='advertisement'], [class*='sponsored'], [id*='sponsored'], [data-ad-slot], [class*='native-ad'], [class*='sponsor'], [aria-label*='advertisement'], s, del, strike, [class*='price'], [class*='discount'], [class*='badge'], [class*='tag'], [class*='rating'], [class*='review'], [class*='genius'], [class*='deal'], [class*='card'], [class*='property'], [data-testid*='price'], [data-testid*='property-card'], iframe[src*='doubleclick'], [id*='taboola'], [id*='outbrain'], [class*='criteo']";

  function scrubText(t) {
    return String(t || "").replace(/\s+/g, " ").trim();
  }

  function escapeCss(ident) {
    return CSS.escape(ident || "");
  }

  function stableSelector(el, root) {
    if (!el || el.nodeType !== 1) return "";
    root = root || document;
    const testid = el.getAttribute("data-testid");
    if (testid) {
      const cand = `[data-testid="${escapeCss(testid)}"]`;
      try { if (root.querySelector(cand) === el) return cand; } catch (_) {}
    }
    if (el.id) {
      const cand = `#${escapeCss(el.id)}`;
      try { if (root.querySelector(cand) === el) return cand; } catch (_) {}
    }
    const path = [];
    let cur = el;
    while (cur && cur.nodeType === 1 && cur !== root && cur.tagName !== "BODY" && cur.tagName !== "HTML") {
      let seg = cur.nodeName.toLowerCase();
      const classes = (cur.className || "").trim().split(/\s+/).filter(Boolean).filter(c => !c.startsWith("ethical-eye"));
      if (classes.length > 0) seg += "." + escapeCss(classes[0]);
      let nth = 1, sib = cur;
      while ((sib = sib.previousElementSibling)) {
        if (sib.nodeName.toLowerCase() === cur.nodeName.toLowerCase()) nth++;
      }
      if (nth > 1) seg += ":nth-of-type(" + nth + ")";
      path.unshift(seg);
      cur = cur.parentElement;
      if (cur && (cur.tagName === "BODY" || cur.tagName === "HTML")) break;
    }
    let selector = path.join(" > ") || el.nodeName.toLowerCase();
    try { if (root.querySelector(selector) === el) return selector; } catch (_) {}
    return selector;
  }

  const elements = [];
  const seen = new Set();
  const roots = [document];
  // include shadow hosts that are open
  const host = document.getElementById("ethical-eye-overlay-host");
  if (host && host.shadowRoot) roots.push(host.shadowRoot);

  for (const root of roots) {
    try {
      for (const el of root.querySelectorAll(UI_SELECTORS)) {
        const rect = el.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) continue;
        const style = getComputedStyle(el);
        if (style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity || 1) < 0.1) continue;
        const text = scrubText(el.innerText || el.textContent || "");
        const sel = stableSelector(el, root);
        if (!sel || seen.has(sel)) continue;
        seen.add(sel);
        elements.push({
          selector: sel,
          tag_name: el.tagName.toLowerCase(),
          text: text.slice(0, 200),
          class_name: el.className || null,
          width: Math.round(rect.width),
          height: Math.round(rect.height),
        });
        if (elements.length >= MAX_ELEMENTS) break;
      }
    } catch (_) {}
    if (elements.length >= MAX_ELEMENTS) break;
  }
  return { elements, count: elements.length };
}
"""

with sync_playwright() as p:
    ctx = p.chromium.launch_persistent_context(
        user_data_dir=str(ROOT / ".tmp_ee_profile3"),
        headless=True,
        viewport={"width": 1366, "height": 900},
        locale="en-IN",
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        args=[
            f"--disable-extensions-except={EXT}",
            f"--load-extension={EXT}",
            "--disable-blink-features=AutomationControlled",
        ],
    )
    page = ctx.new_page()
    page.set_default_timeout(60000)
    resp = page.goto(URL, wait_until="domcontentloaded")
    print("HTTP", resp.status if resp else None, page.url)
    page.wait_for_timeout(6000)
    page.mouse.wheel(0, 2000)
    page.wait_for_timeout(3000)

    res = page.evaluate(GET_DOM_JS)
    elements = res.get("elements", []) or []
    print("ELEMENTS_TOTAL", len(elements))

    sponsored = [e for e in elements if "Sponsored" in (e.get("text") or "")]
    print("SPONSORED_COUNT", len(sponsored))

    first = sponsored[0] if sponsored else None
    out_path = ROOT / "datasets" / "evaluation" / "amazon_sponsored_elem.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(first, f, indent=2, ensure_ascii=False)
    print("SAVED", out_path)

    if first is not None:
        import urllib.request
        payload = {
            "origin": "https://www.amazon.in",
            "title": "Amazon search",
            "mode": "balanced",
            "vision_model": "local_fast",
            "cloud_opt_in": False,
            "elements": [first],
            "text_blocks": [],
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request("http://127.0.0.1:8000/api/v1/scan", data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = resp.read().decode("utf-8")
                result = json.loads(body)
            print("HTTP", resp.status)
            print("findings_count:", result.get("findings_count"))
            print("risk_score:", result.get("risk_score"))
            print("risk_level:", result.get("risk_level"))
            print("stages:", json.dumps(result.get("stages"), indent=2))
        except Exception as e:
            print("SCAN_ERROR", type(e).__name__, e)

    ctx.close()
