import csv, json, time
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
EXT = str((ROOT / "extension").resolve())
OUT = ROOT / "datasets" / "evaluation" / "live_20_sites"
SCR = ROOT / "documentation" / "v3" / "live_20_sites" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)
SCR.mkdir(parents=True, exist_ok=True)

sites = [
 ("1","E-Commerce / Shopping","Amazon India","https://www.amazon.in/s?k=wireless+headphones"),
 ("2","E-Commerce / Shopping","Flipkart","https://www.flipkart.com/search?q=running+shoes"),
 ("3","E-Commerce / Shopping","Myntra","https://www.myntra.com/men-tshirts"),
 ("4","E-Commerce / Shopping","Ajio","https://www.ajio.com/search/?text=sneakers"),
 ("5","Travel & Booking","Booking.com","https://www.booking.com"),
 ("6","Travel & Booking","MakeMyTrip","https://www.makemytrip.com"),
 ("7","Travel & Booking","Goibibo","https://www.goibibo.com"),
 ("8","Travel & Booking","IRCTC","https://www.irctc.co.in/nget/train-search"),
 ("9","Education & EdTech","Udemy","https://www.udemy.com"),
 ("10","Education & EdTech","Coursera","https://www.coursera.org"),
 ("11","Education & EdTech","Unacademy","https://unacademy.com"),
 ("12","Finance & Fintech","Policybazaar","https://www.policybazaar.com"),
 ("13","Finance & Fintech","Groww","https://groww.in"),
 ("14","Finance & Fintech","CRED","https://cred.club"),
 ("15","Utility / SaaS / Downloads","Adobe","https://www.adobe.com/in/"),
 ("16","Utility / SaaS / Downloads","Canva","https://www.canva.com"),
 ("17","News & Media","The Guardian","https://www.theguardian.com/international"),
 ("18","News & Media","NDTV","https://www.ndtv.com"),
 ("19","Benign Control","Wikipedia","https://en.wikipedia.org/wiki/Dark_pattern"),
 ("20","Benign Control","MDN Web Docs","https://developer.mozilla.org/en-US/docs/Web/API"),
]

rows=[]
with sync_playwright() as p:
    ctx = p.chromium.launch_persistent_context(
        user_data_dir=str(ROOT / ".tmp_ee_profile"),
        headless=False,
        args=[f"--disable-extensions-except={EXT}", f"--load-extension={EXT}"],
    )
    page = ctx.new_page()
    errors=[]
    page.on("console", lambda m: errors.append(m.text) if m.type=="error" else None)
    bg = ctx.service_workers[0] if ctx.service_workers else None
    for idx,cls,name,url in sites:
        t0=time.time()
        status="BLOCKED"
        http_status=""
        host_count=0
        shadow_count=0
        elements_count=0
        findings=[]
        stages=None
        console=[]
        try:
            resp = page.goto(url, timeout=30000)
            http_status = resp.status if resp else ""
            page.wait_for_timeout(5000)
            page.mouse.wheel(0,1500)
            page.wait_for_timeout(2000)
            if bg:
                bg.evaluate("""async () => {
                  const tabs = await chrome.tabs.query({active:true,currentWindow:true});
                  if (tabs[0]) chrome.tabs.sendMessage(tabs[0].id, {type:'TRIGGER_SCAN'});
                }""")
            page.wait_for_timeout(12000)
            host_count = page.locator("#ethical-eye-overlay-host").count()
            shadow_count = page.evaluate("""() => {
              const host = document.querySelector('#ethical-eye-overlay-host');
              return host && host.shadowRoot ? host.shadowRoot.querySelectorAll('[data-ee-highlight], .ee-highlight, .ee-badge').length : 0;
            }""")
            if bg:
                res = bg.evaluate("""async () => {
                  const tabs = await chrome.tabs.query({active:true,currentWindow:true});
                  if (!tabs[0]) return null;
                  return await new Promise(resolve => chrome.tabs.sendMessage(tabs[0].id, {type:'GET_PAGE_FINDINGS'}, resolve));
                }""")
                if res:
                    findings = res.get("findings", []) or []
                    stages = res.get("stages")
                domres = bg.evaluate("""async () => {
                  const tabs = await chrome.tabs.query({active:true,currentWindow:true});
                  if (!tabs[0]) return null;
                  return await new Promise(resolve => chrome.tabs.sendMessage(tabs[0].id, {type:'GET_DOM_ELEMENTS'}, resolve));
                }""")
                if domres:
                    elements_count = len(domres.get("elements", []) or [])
            status="LIVE"
        except Exception as e:
            status=f"BLOCKED: {str(e)[:120]}"
        console = list(errors)
        errors.clear()
        shot = SCR / f"{idx}_{name.replace(' ','_')}.jpg"
        try:
            page.screenshot(path=str(shot), type="jpeg", quality=70)
        except Exception:
            pass
        record = {
            "index": idx, "class": cls, "site": name, "url": url, "status": status,
            "http_status": http_status, "host_count": host_count, "shadow_count": shadow_count,
            "elements": elements_count, "findings": len(findings),
            "risk_score": (findings and None) , "console_errors": console,
            "screenshot": str(shot), "duration_ms": round((time.time()-t0)*1000,2),
            "findings_list": findings, "stages": stages
        }
        rows.append(record)
        (OUT / f"{idx}_{name.replace(' ','_')}.json").write_text(json.dumps(record, indent=2, default=str))
        print(idx, name, status, "host", host_count, "shadow", shadow_count, "elements", elements_count, "findings", len(findings))
    ctx.close()

# CSV summary
csv_path = ROOT / "documentation" / "v3" / "live_20_sites_metrics.csv"
with csv_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["index","class","site","url","status","http_status","host_count","shadow_count","elements","findings","duration_ms","screenshot","console_errors"])
    for r in rows:
        w.writerow([r["index"],r["class"],r["site"],r["url"],r["status"],r["http_status"],r["host_count"],r["shadow_count"],r["elements"],r["findings"],r["duration_ms"],r["screenshot"],"; ".join(r["console_errors"])])
print("WROTE", csv_path)
