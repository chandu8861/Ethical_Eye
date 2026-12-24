import json
import urllib.request
import urllib.error

URL = "http://127.0.0.1:8000/api/v1/scan"

payload = {
    "origin": "https://example-shop.local",
    "title": "Example Shop - Checkout",
    "mode": "balanced",
    "vision_model": "local_fast",
    "cloud_opt_in": False,
    "elements": [
        {
            "selector": "#sponsored-banner",
            "tag_name": "div",
            "text": "Sponsored Ad",
            "class_name": "sponsored ad banner",
            "role": "banner",
            "width": 300.0,
            "height": 250.0,
            "font_size": 14.0,
            "opacity": 1.0
        },
        {
            "selector": "#checkout-button",
            "tag_name": "button",
            "text": "Buy Now",
            "type": "submit",
            "width": 180.0,
            "height": 50.0,
            "font_size": 16.0
        },
        {
            "selector": "#prechecked-box",
            "tag_name": "input",
            "type": "checkbox",
            "checked": True,
            "required": False,
            "width": 18.0,
            "height": 18.0
        }
    ],
    "text_blocks": [
        {
            "selector": "#hero-text",
            "text": "Limited time offer! Act now before the deal expires.",
            "tag_name": "h1",
            "context": "hero"
        },
        {
            "selector": "#fine-print",
            "text": "Terms and conditions apply. Sponsored content may include partner offers.",
            "tag_name": "p",
            "context": "footer"
        }
    ]
}

data = json.dumps(payload).encode("utf-8")
req = urllib.request.Request(URL, data=data, method="POST")
req.add_header("Content-Type", "application/json")

try:
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = resp.read().decode("utf-8")
        result = json.loads(body)

    print("HTTP status:", resp.status)
    print("findings_count:", result.get("findings_count"))
    print("risk_score:", result.get("risk_score"))
    print("risk_level:", result.get("risk_level"))
    print("stages:", json.dumps(result.get("stages"), indent=2))
except urllib.error.HTTPError as e:
    print("HTTPError:", e.code, e.read().decode("utf-8", errors="replace"))
except Exception as e:
    print("Error:", type(e).__name__, e)
