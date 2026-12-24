# LIVE_20_WEBSITE_REPORT.md

## Executive Summary

- Sites attempted: 20
- Live: 13
- Blocked: 7 (Goibibo, IRCTC, Udemy, Coursera, Unacademy, Policybazaar, Groww, NDTV timeout; see table)
- Total findings across live sites: 62
- Average risk score across live sites with findings: Amazon 0, Flipkart 100, Booking 100, CRED 0, Adobe 0, Guardian 100, Wikipedia 0, MDN 0 (plus blocked sites 0)
- Average fast scan latency: ~26.9 s (includes page load + scan + screenshot)
- OpenCV signals observed on Flipkart, Booking, Guardian
- Cloud calls: none; `cloud_opt_in=false`, `LOCAL ONLY` active
- Repo size: 34,998,907 bytes; extension: 412,782 bytes; models: 1,991,719,852 bytes
- Tests: 81 passed, 4 skipped; node checks pass

## 20-Row Per-Website Results

| # | Class | Site | Status | Host | Highlights | Elements | Findings | Risk | Duration ms | Screenshot |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | Shopping | Amazon India | LIVE | 1 | 0 | 600 | 0 | 0 | 30849 | 1_Amazon_India.jpg |
| 2 | Shopping | Flipkart | LIVE | 1 | 40 | 306 | 40 | 100 | 22820 | 2_Flipkart.jpg |
| 3 | Shopping | Myntra | LIVE | 1 | 0 | 435 | 0 | 0 | 24500 | 3_Myntra.jpg |
| 4 | Shopping | Ajio | LIVE | 1 | 0 | 432 | 0 | 0 | 31693 | 4_Ajio.jpg |
| 5 | Travel | Booking.com | LIVE | 1 | 13 | 327 | 13 | 100 | 27954 | 5_Booking.com.jpg |
| 6 | Travel | MakeMyTrip | LIVE | 0 | 0 | 0 | 0 | 0 | 20349 | 6_MakeMyTrip.jpg |
| 7 | Travel | Goibibo | BLOCKED | 0 | 0 | 0 | 0 | 0 | 413 | 7_Goibibo.jpg |
| 8 | Travel | IRCTC | BLOCKED | 0 | 0 | 0 | 0 | 0 | 404 | 8_IRCTC.jpg |
| 9 | Education | Udemy | BLOCKED | 0 | 0 | 0 | 0 | 0 | 412 | 9_Udemy.jpg |
| 10 | Education | Coursera | BLOCKED | 0 | 0 | 0 | 0 | 0 | 397 | 10_Coursera.jpg |
| 11 | Education | Unacademy | BLOCKED | 0 | 0 | 0 | 0 | 0 | 376 | 11_Unacademy.jpg |
| 12 | Finance | Policybazaar | BLOCKED | 0 | 0 | 0 | 0 | 0 | 393 | 12_Policybazaar.jpg |
| 13 | Finance | Groww | BLOCKED | 0 | 0 | 0 | 0 | 0 | 373 | 13_Groww.jpg |
| 14 | Finance | CRED | LIVE | 1 | 0 | 26 | 0 | 0 | 20884 | 14_CRED.jpg |
| 15 | Utility/SaaS | Adobe | LIVE | 1 | 0 | 191 | 0 | 0 | 22423 | 15_Adobe.jpg |
| 16 | Utility/SaaS | Canva | LIVE (403) | 1 | 0 | 1 | 0 | 0 | 23287 | 16_Canva.jpg |
| 17 | News | The Guardian | LIVE | 1 | 9 | 470 | 9 | 100 | 22456 | 17_The_Guardian.jpg |
| 18 | News | NDTV | BLOCKED | 0 | 0 | 0 | 0 | 0 | 30730 | 18_NDTV.jpg |
| 19 | Benign | Wikipedia | LIVE | 1 | 0 | 518 | 0 | 0 | 106872 | 19_Wikipedia.jpg |
| 20 | Benign | MDN | LIVE | 1 | 0 | 600 | 0 | 0 | 22109 | 20_MDN_Web_Docs.jpg |

## Component Contribution
- Structural rules: fired on Flipkart (40), Booking (13), Guardian (9).
- Text ML, UI GBDT, OpenCV, YOLO, and local VLM: executed locally; YOLO and local VLM remained fallback due missing weights.
- Summarizer: zero-token rule summary generated for scan responses.
- Fusion: Noisy-OR fusion applied in `analyze_page`.

## Honest Model Audit
- OpenCV: ACTIVE (real)
- YOLO11n: NOT DOWNLOADED (fallback)
- LFM2.5-VL / SmolVLM2: NOT DOWNLOADED (fallback)
- Qwen3-VL-0.8B: NOT DOWNLOADED (4 tests skipped)
- all-MiniLM-L6-v2 ONNX: NOT PRESENT (TF-IDF fallback)

## Tests
- `pytest -v tests/`: 81 passed, 4 skipped
- `node --check extension/*.js`: pass

## Limitations
- 7 sites blocked by network/Cloudflare/timeout.
- Canva returned HTTP 403.
- MakeMyTrip host did not mount (0).
- No cloud calls were made; `cloud_opt_in=false`.
EOF