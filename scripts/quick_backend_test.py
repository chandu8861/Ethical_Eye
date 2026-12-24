import json, time, urllib.request
from playwright.sync_api import sync_playwright
ROOT=__import__('pathlib').Path(__file__).resolve().parent.parent
EXT=str((ROOT/'extension').resolve())
with sync_playwright() as p:
    ctx=p.chromium.launch_persistent_context(user_data_dir=str(ROOT/'.tmp_ee_profile2'), headless=True, viewport={'width':1366,'height':900}, args=[f'--disable-extensions-except={EXT}', f'--load-extension={EXT}'])
    page=ctx.new_page()
    page.goto('https://www.amazon.in/s?k=wireless+headphones', wait_until='domcontentloaded', timeout=45000)
    page.wait_for_timeout(8000)
    bg=ctx.service_workers[0]
    dom=bg.evaluate("""async()=>{const tabs=await chrome.tabs.query({active:true,currentWindow:true}); return await new Promise(r=>chrome.tabs.sendMessage(tabs[0].id,{type:'GET_DOM_ELEMENTS'},r));}""")
    print('elements', len(dom['elements']))
    payload={'origin':page.url,'title':page.title(),'elements':dom['elements'],'text_blocks':dom['text_blocks'],'mode':'balanced','metadata':{'elements_scanned':len(dom['elements']),'text_blocks_scanned':len(dom['text_blocks']),'is_full_page':True}}
    req=urllib.request.Request('http://127.0.0.1:8000/api/v1/scan', data=json.dumps(payload).encode(), headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data=json.loads(resp.read())
    print('findings', len(data.get('findings',[])))
    print('risk', data.get('risk_score'))
    print('stages', {k: len((v or {}).get('findings') or []) for k,v in (data.get('stages') or {}).items()})
    ctx.close()
