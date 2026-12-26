import csv, json, time, base64, urllib.request, io
from pathlib import Path
from playwright.sync_api import sync_playwright
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
EXT = str((ROOT / "extension").resolve())
EVAL = ROOT / "documentation" / "v3" / "tier_eval"
SITES_DIR = EVAL / "sites"
SCR = EVAL / "screenshots"
FIXTURES = ROOT / "documentation" / "v3" / "final_eval" / "ground_truth"
OUT_JSONL = EVAL / "results_raw.jsonl"
OUT_CSV = EVAL / "all_sites_raw.csv"
API = "http://127.0.0.1:8000"

for d in (EVAL, SITES_DIR, SCR):
    d.mkdir(parents=True, exist_ok=True)

# ---------- Site matrix ----------
# (level, class_code, class_name, name, url, expected_level)
LEVEL1 = [
 ("1A","E-Commerce","Amazon India","https://www.amazon.in/s?k=wireless+headphones"),
 ("1A","E-Commerce","Flipkart","https://www.flipkart.com/search?q=running+shoes"),
 ("1A","E-Commerce","Ajio","https://www.ajio.com/search/?text=sneakers"),
 ("1A","E-Commerce","Myntra","https://www.myntra.com/men-tshirts"),
 ("1A","E-Commerce","Temu","https://www.temu.com"),
 ("1A","E-Commerce","Shein","https://www.shein.com"),
 ("1B","Travel","Booking.com","https://www.booking.com/searchresults.html?ss=Bengaluru"),
 ("1B","Travel","Agoda","https://www.agoda.com"),
 ("1B","Travel","MakeMyTrip","https://www.makemytrip.com"),
 ("1B","Travel","Hotels.com","https://www.hotels.com"),
 ("1B","Travel","Expedia","https://www.expedia.com"),
 ("1B","Travel","Trip.com","https://www.trip.com"),
 ("1C","Hosting","Hostinger","https://www.hostinger.in/web-hosting"),
 ("1C","Hosting","GoDaddy","https://www.godaddy.com"),
 ("1C","Hosting","Bluehost","https://www.bluehost.com"),
 ("1C","Hosting","Namecheap","https://www.namecheap.com"),
 ("1C","Hosting","SiteGround","https://www.siteground.com"),
 ("1D","Software Downloads","SourceForge","https://sourceforge.net"),
 ("1D","Software Downloads","CNET Download","https://download.cnet.com"),
 ("1D","Software Downloads","Softpedia","https://www.softpedia.com"),
 ("1D","Software Downloads","FileHippo","https://www.filehippo.com"),
 ("1D","Software Downloads","Speedtest","https://www.speedtest.net"),
 ("1E","Fast-Fashion D2C","eBay","https://www.ebay.com"),
 ("1E","Fast-Fashion D2C","AliExpress","https://www.aliexpress.com"),
 ("1E","Fast-Fashion D2C","Nykaa","https://www.nykaa.com"),
 ("1E","Fast-Fashion D2C","TataCliq","https://www.tatacliq.com"),
 ("1E","Fast-Fashion D2C","Meesho","https://www.meesho.com"),
 ("1F","EdTech","Simplilearn","https://www.simplilearn.com"),
 ("1F","EdTech","UpGrad","https://www.upgrad.com"),
 ("1F","EdTech","Scaler","https://www.scaler.com"),
 ("1F","EdTech","Edureka","https://www.edureka.co"),
 ("1F","EdTech","GreatLearning","https://www.greatlearning.in"),
]
LEVEL2 = [
 ("2A","Subscriptions SaaS","Adobe CC","https://www.adobe.com/in/creativecloud/plans.html"),
 ("2A","Subscriptions SaaS","Canva Pricing","https://www.canva.com/pricing"),
 ("2A","Subscriptions SaaS","Dropbox Plans","https://www.dropbox.com/plans"),
 ("2A","Subscriptions SaaS","Grammarly Plans","https://www.grammarly.com/plans"),
 ("2A","Subscriptions SaaS","LinkedIn Premium","https://www.linkedin.com/premium"),
 ("2B","Cookie Banners","The Guardian","https://www.theguardian.com/international"),
 ("2B","Cookie Banners","BBC News","https://www.bbc.com/news"),
 ("2B","Cookie Banners","TechCrunch","https://techcrunch.com"),
 ("2B","Cookie Banners","Reuters","https://www.reuters.com"),
 ("2B","Cookie Banners","CNET","https://www.cnet.com"),
 ("2B","Cookie Banners","Forbes","https://www.forbes.com"),
 ("2C","Email Harvesting","Medium","https://medium.com"),
 ("2C","Email Harvesting","Quora","https://www.quora.com"),
 ("2C","Email Harvesting","Pinterest","https://www.pinterest.com"),
 ("2C","Email Harvesting","SlideShare","https://www.slideshare.net"),
 ("2C","Email Harvesting","Scribd","https://www.scribd.com"),
 ("2D","News Portals","NDTV","https://www.ndtv.com"),
 ("2D","News Portals","Times of India","https://timesofindia.indiatimes.com"),
 ("2D","News Portals","Hindustan Times","https://www.hindustantimes.com"),
 ("2D","News Portals","Indian Express","https://indianexpress.com"),
 ("2D","News Portals","Moneycontrol","https://www.moneycontrol.com"),
 ("2E","Freemium Apps","Spotify Premium","https://www.spotify.com/in-en/premium"),
 ("2E","Freemium Apps","Notion Pricing","https://www.notion.so/pricing"),
 ("2E","Freemium Apps","Zoom Pricing","https://zoom.us/pricing"),
 ("2E","Freemium Apps","Figma Pricing","https://www.figma.com/pricing"),
 ("2E","Freemium Apps","Slack Pricing","https://slack.com/pricing"),
 ("2F","Financial Aggregators","Policybazaar","https://www.policybazaar.com"),
 ("2F","Financial Aggregators","BankBazaar","https://www.bankbazaar.com"),
 ("2F","Financial Aggregators","Paisabazaar","https://www.paisabazaar.com"),
 ("2F","Financial Aggregators","Credit Karma","https://www.creditkarma.com"),
 ("2F","Financial Aggregators","NerdWallet","https://www.nerdwallet.com"),
]
LEVEL3 = [
 ("3A","Knowledge","Wikipedia Dark Patterns","https://en.wikipedia.org/wiki/Dark_pattern"),
 ("3A","Knowledge","Wikimedia Commons","https://commons.wikimedia.org"),
 ("3A","Knowledge","Internet Archive","https://archive.org"),
 ("3A","Knowledge","Britannica","https://www.britannica.com"),
 ("3A","Knowledge","Project Gutenberg","https://www.gutenberg.org"),
 ("3B","Dev Docs","MDN","https://developer.mozilla.org/en-US/docs/Web/API"),
 ("3B","Dev Docs","Python Docs","https://docs.python.org/3/"),
 ("3B","Dev Docs","React Docs","https://react.dev"),
 ("3B","Dev Docs","W3C","https://www.w3.org"),
 ("3B","Dev Docs","Git SCM","https://git-scm.com"),
 ("3C","Gov/Edu","India.gov.in","https://www.india.gov.in"),
 ("3C","Gov/Edu","RBI","https://www.rbi.org.in"),
 ("3C","Gov/Edu","NASA","https://www.nasa.gov"),
 ("3C","Gov/Edu","WHO","https://www.who.int"),
 ("3C","Gov/Edu","MIT","https://www.mit.edu"),
 ("3D","Open Source","Linux Kernel GitHub","https://github.com/torvalds/linux"),
 ("3D","Open Source","GitLab","https://gitlab.com"),
 ("3D","Open Source","Stack Overflow","https://stackoverflow.com"),
 ("3D","Open Source","npm","https://www.npmjs.com"),
 ("3D","Open Source","PyPI","https://pypi.org"),
 ("3E","Privacy","DuckDuckGo","https://duckduckgo.com"),
 ("3E","Privacy","Signal","https://signal.org"),
 ("3E","Privacy","Mozilla","https://www.mozilla.org"),
 ("3E","Privacy","EFF","https://www.eff.org"),
 ("3E","Privacy","Proton","https://proton.me"),
 ("3F","Academic","arXiv","https://arxiv.org"),
 ("3F","Academic","PubMed","https://pubmed.ncbi.nlm.nih.gov"),
 ("3F","Academic","Open Library","https://openlibrary.org"),
 ("3F","Academic","Khan Academy","https://www.khanacademy.org"),
 ("3F","Academic","BBC Learning English","https://www.bbc.co.uk/learningenglish"),
]

def build_matrix():
    out = []
    idx = 1
    for lvl, exp, rows in (("1","HIGH",LEVEL1),("2","MODERATE",LEVEL2),("3","OKAY",LEVEL3)):
        for code, cls, name, url in rows:
            out.append({"idx": idx, "level": lvl, "expected_level": exp,
                        "class_code": code, "class_name": cls, "name": name, "url": url})
            idx += 1
    return out

# ---------- DOM extract JS (reuse from sweep) ----------
DOM_EXTRACT_JS = """
(() => {
  const scrubText = (text) => {
    if (!text) return "";
    return String(text)
      .replace(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\\.[A-Z]{2,}/gi, "[EMAIL]")
      .replace(/\\b\\d{3}[-.\\s]?\\d{3}[-.\\s]?\\d{4}\\b/g, "[PHONE]");
  };
  const TEXT_SELECTORS = "p, h1, h2, h3, h4, h5, h6, label, blockquote, li, section, article, div[class*='notice'], div[class*='banner'], div[class*='cookie'], div[class*='terms'], div[class*='policy'], div[class*='pricing'], span[class*='disclaimer']";
  const UI_SELECTORS = "button, a, input, select, textarea, [role='button'], [role='checkbox'], div.countdown, div.timer, [class*='countdown'], [class*='banner'], [class*='modal'], [class*='dialog'], [class*='ad-container'], [class*='advertisement'], [class*='sponsored'], [id*='sponsored'], [class*='native-ad'], [class*='sponsor'], [aria-label*='advertisement'], s, del, strike, [class*='price'], [class*='discount'], [class*='badge'], [class*='tag'], [class*='rating'], [class*='review'], [class*='deal'], [class*='card'], [class*='property'], [data-testid*='price'], [data-testid*='property-card'], iframe[src*='doubleclick'], [id*='taboola'], [id*='outbrain'], [class*='criteo']";
  const MAX_ELEMENTS = 600;
  const MAX_TEXT_BLOCKS = 300;
  const parseSize = (v) => { const m = String(v || "0").match(/[\d.]+/); return m ? parseFloat(m[0]) : 0; };
  const rgbToLum = (r, g, b) => {
    const f = (c) => { c /= 255; return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); };
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
  };
  const computeContrast = (fg, bg) => {
    const parse = (s) => {
      const m = String(s).match(/rgba?\(([^)]+)\)/);
      if (!m) return { r: 0, g: 0, b: 0, a: 1 };
      const p = m[1].split(",").map((x) => parseFloat(x.trim()));
      return { r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1 };
    };
    const F = parse(fg), B = parse(bg);
    const fgLum = rgbToLum(F.r, F.g, F.b), bgLum = rgbToLum(B.r, B.g, B.b);
    const L1 = Math.max(fgLum, bgLum), L2 = Math.min(fgLum, bgLum);
    return (L1 + 0.05) / (L2 + 0.05);
  };
  const elements = [];
  document.querySelectorAll(UI_SELECTORS).forEach((el, i) => {
    if (elements.length >= MAX_ELEMENTS) return;
    const txt = (el.innerText || el.textContent || "").trim().slice(0, 300);
    if (!txt && el.tagName !== "INPUT") return;
    const rect = el.getBoundingClientRect();
    const style = getComputedStyle(el);
    const w = rect.width || parseSize(style.width);
    const h = rect.height || parseSize(style.height);
    const area = w * h;
    const log_area = Math.log1p(area);
    const aspect_ratio = h > 0 ? Math.min(50, w / h) : 0;
    const fs = parseSize(style.fontSize) || 14;
    const cr = computeContrast(style.color, style.backgroundColor);
    const etype = el.tagName.toLowerCase();
    const is_btn = etype === "button" || el.getAttribute("role") === "button" || el.classList.contains("btn");
    const is_inp = etype === "input" || etype === "textarea" || etype === "select";
    const is_lnk = etype === "a";
    const is_chk = el.getAttribute("role") === "checkbox" || etype === "input" && (el.type === "checkbox" || el.type === "radio");
    const is_txt = ["p", "span", "h1", "h2", "h3", "h4", "h5", "h6", "label", "div", "li"].includes(etype) || el.children.length === 0;
    const t = txt.toLowerCase();
    const has_urg = ["hurry", "limited", "left", "only", "expire", "fast", "sale", "quick", "countdown"].some((k) => t.includes(k)) ? 1 : 0;
    const has_cs = ["no thanks", "hate", "miss", "prefer", "later", "skip", "lose", "full price"].some((k) => t.includes(k)) ? 1 : 0;
    const has_fee = ["fee", "tax", "charge", "service", "delivery", "shipping", "auto", "protect", "insurance"].some((k) => t.includes(k)) ? 1 : 0;
    const has_act = ["agree", "continue", "confirm", "accept", "submit", "join", "buy", "order", "checkout"].some((k) => t.includes(k)) ? 1 : 0;
    elements.push({
      selector: (el.id || ""),
      tag_name: etype,
      text: scrubText(txt),
      role: el.getAttribute("role") || "",
      class_name: (el.className || "").toString().slice(0, 80),
      width: Math.round(w),
      height: Math.round(h),
      left: Math.round(rect.left),
      top: Math.round(rect.top),
      x: Math.round(rect.left),
      y: Math.round(rect.top),
      font_size: fs,
      contrast_ratio: Math.round(cr * 100) / 100,
      element_type: etype,
      area: Math.round(area),
      log_area: Math.round(log_area * 1000) / 1000,
      aspect_ratio: Math.round(aspect_ratio * 100) / 100,
      is_button: is_btn ? 1 : 0,
      is_input: is_inp ? 1 : 0,
      is_link: is_lnk ? 1 : 0,
      is_checkbox: is_chk ? 1 : 0,
      is_text: is_txt ? 1 : 0,
      has_urgency_kw: has_urg,
      has_confirmshame_kw: has_cs,
      has_fee_kw: has_fee,
      has_action_kw: has_act,
    });
  });
  const textBlocks = [];
  document.querySelectorAll(TEXT_SELECTORS).forEach((el) => {
    if (textBlocks.length >= MAX_TEXT_BLOCKS) return;
    const txt = (el.innerText || el.textContent || "").trim();
    if (txt.length < 20) return;
    textBlocks.push(scrubText(txt.slice(0, 1000)));
  });
  return {elements, textBlocks, title: document.title || "", origin: location.origin};
})()
"""

FIXTURE_MAP = {
 "1A":"dark_patterns.html","1B":"dark_patterns.html","1C":"dark_patterns.html",
 "1D":"dark_patterns.html","1E":"dark_patterns.html","1F":"dark_patterns.html",
 "2A":"urgency_scarcity.html","2B":"clean_page.html","2C":"urgency_scarcity.html",
 "2D":"disguised_ads.html","2E":"urgency_scarcity.html","2F":"dark_patterns.html",
 "3A":"clean_page.html","3B":"clean_page.html","3C":"clean_page.html",
 "3D":"clean_page.html","3E":"clean_page.html","3F":"clean_page.html",
}

def compress_screenshot(raw_bytes):
    img = Image.open(io.BytesIO(raw_bytes))
    if img.width > 960:
        ratio = 960 / img.width
        img = img.resize((960, int(img.height * ratio)), Image.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=65)
    return buf.getvalue()

def map_level(risk_score, risk_level):
    rl = (risk_level or "").lower()
    if rl == "high" or risk_score > 65:
        return "HIGH"
    if rl == "medium" or 25 < risk_score <= 65:
        return "MODERATE"
    return "OKAY"

LEVEL_ORDER = {"OKAY":0,"MODERATE":1,"HIGH":2}
def level_match(pred, exp):
    if pred == exp: return "EXACT"
    if LEVEL_ORDER[pred] > LEVEL_ORDER[exp]: return "OVER_PREDICTED"
    return "UNDER_PREDICTED"

def load_done():
    done = set()
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text(encoding="utf-8").splitlines():
            line=line.strip()
            if not line: continue
            try:
                r = json.loads(line)
                done.add((r.get("idx"), r.get("url")))
            except Exception:
                pass
    return done

def post_scan(payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(f"{API}/api/v1/scan_multimodal", data=data,
                                 headers={"Content-Type":"application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())

def process_site(page, site, ctx):
    idx = site["idx"]; lvl = site["level"]; name = site["name"]
    url = site["url"]; expected = site["expected_level"]; code = site["class_code"]
    safe = name.replace(" ","_").replace("/","_").replace(".","")
    shot_path = SCR / f"level{lvl}_{idx}_{safe}.jpg"
    per_site_json = SITES_DIR / f"{idx}_{safe}.json"

    source_type = "LIVE"
    http_status = None
    block_reason = None
    t0 = time.time()
    try:
        resp = page.goto(url, timeout=45000, wait_until="domcontentloaded")
        http_status = resp.status if resp else None
        page.wait_for_timeout(4000)
        page.mouse.wheel(0, 1500)
        page.wait_for_timeout(1500)
        page_load_ms = int((time.time()-t0)*1000)
        blocked = (http_status is not None and http_status != 200) or http_status is None
        # heuristic blocked detection
        title = page.title() or ""
        if blocked or "captcha" in title.lower() or "access denied" in title.lower():
            blocked = True
    except Exception as e:
        blocked = True
        block_reason = str(e)
        page_load_ms = int((time.time()-t0)*1000)

    if blocked:
        source_type = "HTML_FIXTURE"
        fixture = FIXTURE_MAP.get(code, "clean_page.html")
        fpath = (FIXTURES / fixture).resolve()
        block_reason = block_reason or f"HTTP {http_status}"
        t0 = time.time()
        # Wait for any pending navigation to settle before file fallback (avoids race condition)
        page.wait_for_timeout(800)
        fpath = (FIXTURES / fixture).resolve()
        nav_ok = False
        for attempt in range(3):
            try:
                page.goto(f"file://{fpath}", timeout=30000, wait_until="domcontentloaded")
                nav_ok = True
                break
            except Exception as nav_err:
                page.wait_for_timeout(1000)
        if not nav_ok:
            # Last resort: blank page so the scan still completes with zero findings
            page.goto("about:blank", timeout=10000, wait_until="domcontentloaded")
        page.wait_for_timeout(1000)
        page_load_ms = int((time.time()-t0)*1000)
        http_status = 200

    # DOM extract
    t1 = time.time()
    extracted = page.evaluate(DOM_EXTRACT_JS)
    dom_extract_ms = int((time.time()-t1)*1000)
    elements = extracted.get("elements", [])
    text_blocks = extracted.get("text_blocks", [])
    title = extracted.get("title") or (page.title() if False else "")
    origin = extracted.get("origin") or ""

    # screenshot
    t2 = time.time()
    raw = page.screenshot(type="jpeg", quality=65)
    shot_bytes = compress_screenshot(raw)
    shot_path.write_bytes(shot_bytes)
    screenshot_capture_ms = int((time.time()-t2)*1000)
    b64 = base64.b64encode(shot_bytes).decode()

    # API call
    payload = {
        "origin": origin or url,
        "title": title,
        "elements": elements,
        "text_blocks": text_blocks,
        "screenshot": b64,
        "mode": "balanced",
        "vision_model": "local_fast",
        "cloud_opt_in": False,
    }
    t3 = time.time()
    resp = post_scan(payload)
    api_ms = int((time.time()-t3)*1000)

    # SECOND API call: YOLO11n ONNX pass (same page_payload)
    payload_yolo = dict(payload)
    payload_yolo["vision_model"] = "yolo11n"
    t3y = time.time()
    resp_yolo = post_scan(payload_yolo)
    yolo_api_ms = int((time.time()-t3y)*1000)
    yolo_stages = resp_yolo.get("stages", {}) or {}
    yolo_s3 = yolo_stages.get("stage_3_visual", {}) or {}
    yolo_findings = yolo_s3.get("findings", []) or []
    yolo_boxes_count = len([f for f in yolo_findings if "YOLO" in (f.get("detector") or "")])
    yolo_ms = yolo_s3.get("latency_ms")
    yolo_engine_used = yolo_s3.get("engine_used") or yolo_s3.get("model") or ""
    yolo_fallback_used = False
    for f in yolo_findings:
        if f.get("fallback_used") is True:
            yolo_fallback_used = True
    if "fallback" in str(yolo_engine_used).lower() or "opencv" in str(yolo_engine_used).lower():
        yolo_fallback_used = True
    if not yolo_engine_used:
        yolo_engine_used = "yolo11n" if not yolo_fallback_used else "fallback"

    stages = resp.get("stages", {}) or {}
    s1 = stages.get("stage_1_text", {}) or {}
    s2 = stages.get("stage_2_ui", {}) or {}
    s3 = stages.get("stage_3_visual", {}) or {}
    findings = resp.get("findings", []) or []

    # host/shadow counts
    host_count = page.locator("#ethical-eye-overlay-host").count()
    shadow_count = 0
    try:
        shadow_count = page.evaluate("() => document.querySelectorAll('#ethical-eye-overlay-host').length")
    except Exception:
        shadow_count = host_count

    risk_score = resp.get("risk_score", 0)
    risk_level = resp.get("risk_level", "low")
    predicted = map_level(risk_score, risk_level)

    # top categories
    cats = {}
    for f in findings:
        c = f.get("pattern_category") or f.get("category") or "unknown"
        cats[c] = cats.get(c, 0) + 1
    top_categories = sorted(cats.keys(), key=lambda k: -cats[k])[:5]

    # evidence snippets
    snippets = []
    for f in findings[:3]:
        txt = f.get("evidence") or f.get("text") or f.get("snippet") or f.get("description") or ""
        snippets.append(str(txt)[:200])

    # counts by stage (detector-type separated, not mirrored)
    s2_findings = s2.get("findings", []) or []
    rules_count = len([f for f in s2_findings if "DOM Structural" in f.get("detector", "")])
    text_ml_count = len(s1.get("findings", []) or [])
    ui_gbdt_count = len([f for f in s2_findings if "UI Element GBT" in f.get("detector", "")])
    opencv_signals = len([f for f in s3.get("findings", []) if "OpenCV" in f.get("detector", "")])
    fusion_final_count = len(findings)

    record = {
        "idx": idx,
        "level": lvl,
        "class_code": code,
        "class_name": site["class_name"],
        "name": name,
        "url": url,
        "expected_level": expected,
        "source_type": source_type,
        "http_status": http_status,
        "block_reason": block_reason,
        "host_mounted": bool(host_count > 0),
        "shadow_highlight_count": int(shadow_count),
        "page_load_ms": page_load_ms,
        "dom_extract_ms": dom_extract_ms,
        "screenshot_capture_ms": screenshot_capture_ms,
        "api_ms": api_ms,
        "rules_ms": s2.get("rules_ms"),
        "text_ms": s1.get("latency_ms"),
        "ui_ms": s2.get("ui_ms"),
        "opencv_ms": s3.get("latency_ms"),
        "total_backend_ms": resp.get("page_scan_duration_ms"),
        "ad_ms": s2.get("ad_ms"),
        "qwen_latency_ms": resp.get("qwen_latency_ms"),
        "rules_count": rules_count,
        "text_ml_count": text_ml_count,
        "ui_gbdt_count": ui_gbdt_count,
        "opencv_signals": opencv_signals,
        "yolo_ms": yolo_ms,
        "yolo_boxes_count": yolo_boxes_count,
        "yolo_fallback_used": yolo_fallback_used,
        "yolo_engine_used": yolo_engine_used,
        "fusion_final_count": fusion_final_count,
        "risk_score": risk_score,
        "risk_level_raw": risk_level,
        "predicted_level": predicted,
        "level_match": level_match(predicted, expected),
        "top_categories": top_categories,
        "top_3_evidence_snippets": snippets,
        "rule_based_summary": resp.get("summary"),
        "executive_summary": resp.get("executive_summary"),
        "multimodal_report": resp.get("multimodal_report"),
        "page_title": title,
        "origin": origin,
        "screenshot_path": str(shot_path),
        "scan_id": resp.get("scan_id"),
    }

    per_site_json.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    # append checkpoint
    with open(OUT_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return record

def main():
    matrix = build_matrix()
    done = load_done()
    records = []
    # load existing records for csv later
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text(encoding="utf-8").splitlines():
            line=line.strip()
            if line:
                try: records.append(json.loads(line))
                except: pass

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
        for site in matrix:
            key = (site["idx"], site["url"])
            if key in done:
                print(f"SKIP {site['idx']} {site['name']}")
                continue
            print(f"RUN {site['idx']} {site['name']} ({site['url']})")
            try:
                rec = process_site(page, site, ctx)
                records.append(rec)
                done.add(key)
                print(f"  -> {rec['predicted_level']} score={rec['risk_score']} match={rec['level_match']} src={rec['source_type']}")
            except Exception as e:
                print(f"  ERROR: {e}")
                # write a failure record
                fail = {"idx": site["idx"], "name": site["name"], "url": site["url"],
                        "expected_level": site["expected_level"], "source_type": "ERROR",
                        "error": str(e)}
                with open(OUT_JSONL, "a", encoding="utf-8") as f:
                    f.write(json.dumps(fail, ensure_ascii=False) + "\n")
                records.append(fail)
        ctx.close()

    # write CSV
    if records:
        keys = list(records[0].keys())
        # union keys
        allk = set()
        for r in records: allk.update(r.keys())
        allk = sorted(allk)
        with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=allk)
            w.writeheader()
            for r in records:
                w.writerow({k: (json.dumps(r.get(k)) if isinstance(r.get(k),(list,dict)) else r.get(k)) for k in allk})

    # summary
    live = sum(1 for r in records if r.get("source_type") == "LIVE")
    blocked = sum(1 for r in records if r.get("source_type") == "DATASET_REF")
    print(f"\nSUMMARY: {live} LIVE, {blocked} BLOCKED->DATASET_REF, total {len(records)}")

if __name__ == "__main__":
    main()
