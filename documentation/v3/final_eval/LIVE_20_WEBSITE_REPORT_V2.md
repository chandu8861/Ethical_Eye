# LIVE 20 WEBSITE REPORT V2 (Backend-Only)

## Executive Summary

- Total sites evaluated: 20
- Live sites: 11
- Blocked / unreachable sites: 9
- Total unique findings (live sites): 78
- Mean risk score (live sites): 90.35
- Backend-only components: Text NLP, UI/Structural, DOM Pricing Rules
- Excluded component: OpenCV Visual (frontend/visual rendering — not backend-only)

## Methodology

- Results are sourced exclusively from the backend pipeline output in `datasets/evaluation/live_20_sites/*.json`.
- **Backend-only results**: component counts aggregate Text NLP (stage_1_text), UI/Structural (stage_2_ui), and DOM Pricing Rules. OpenCV Visual (screenshot/rendering-based) is excluded as it is a frontend/visual signal.
- `findings` = unique deduplicated findings; component fields (`text_findings`, `ui_findings`, `rules_findings`, `opencv_findings`) = raw per-component detection counts (may overlap).
- `backend_only_findings` = text_findings + ui_findings + rules_findings.
- Top 5 findings per site are taken from the pipeline's `top_findings` (ranked by confidence/severity).
- Risk score: 0–100, higher = more dark-pattern risk. Blocked sites have no score.

## Per-Site Results

| # | Site | Class | Status | Risk Score | Findings | Text | UI | Rules | OpenCV | Backend-Only |
|---|------|-------|--------|------------|----------|------|----|-------|--------|--------------|
| 1 | Amazon India | E-Commerce / Shopping | LIVE | 100.0 | 11 | 138 | 124 | 14 | 0 | 276 |
| 2 | Flipkart | E-Commerce / Shopping | LIVE | 100.0 | 9 | 22 | 51 | 1 | 1 | 74 |
| 3 | Myntra | E-Commerce / Shopping | LIVE | 97.8 | 6 | 44 | 79 | 0 | 0 | 123 |
| 4 | Ajio | E-Commerce / Shopping | LIVE | 100.0 | 9 | 78 | 156 | 41 | 42 | 275 |
| 5 | Booking.com | Travel & Booking | LIVE | 99.9 | 7 | 57 | 20 | 24 | 12 | 101 |
| 6 | MakeMyTrip | Travel & Booking | BLOCKED: Page.evaluate: Execution context was destroyed, most likely because of a navigation | — | 0 | 0 | 0 | 0 | 0 | 0 |
| 7 | Goibibo | Travel & Booking | BLOCKED: Page.goto: net::ERR_ABORTED at https://www.goibibo.com/
Call log:
  - navigating to "https://www.goibibo.com/", waiting  | — | 0 | 0 | 0 | 0 | 0 | 0 |
| 8 | IRCTC | Travel & Booking | BLOCKED: Page.goto: net::ERR_ABORTED at https://www.irctc.co.in/nget/train-search
Call log:
  - navigating to "https://www.irctc. | — | 0 | 0 | 0 | 0 | 0 | 0 |
| 9 | Udemy | Education & EdTech | BLOCKED: Page.goto: net::ERR_ABORTED at https://www.udemy.com/
Call log:
  - navigating to "https://www.udemy.com/", waiting unti | — | 0 | 0 | 0 | 0 | 0 | 0 |
| 10 | Coursera | Education & EdTech | BLOCKED: Page.goto: net::ERR_ABORTED at https://www.coursera.org/
Call log:
  - navigating to "https://www.coursera.org/", waitin | — | 0 | 0 | 0 | 0 | 0 | 0 |
| 11 | Unacademy | Education & EdTech | BLOCKED: Page.goto: net::ERR_ABORTED at https://unacademy.com/
Call log:
  - navigating to "https://unacademy.com/", waiting unti | — | 0 | 0 | 0 | 0 | 0 | 0 |
| 12 | Policybazaar | Finance & Fintech | BLOCKED: Page.goto: net::ERR_ABORTED at https://www.policybazaar.com/
Call log:
  - navigating to "https://www.policybazaar.com/" | — | 0 | 0 | 0 | 0 | 0 | 0 |
| 13 | Groww | Finance & Fintech | BLOCKED: Page.goto: net::ERR_ABORTED at https://groww.in/
Call log:
  - navigating to "https://groww.in/", waiting until "domcont | — | 0 | 0 | 0 | 0 | 0 | 0 |
| 14 | CRED | Finance & Fintech | BLOCKED: Page.goto: net::ERR_ABORTED at https://cred.club/
Call log:
  - navigating to "https://cred.club/", waiting until "domco | — | 0 | 0 | 0 | 0 | 0 | 0 |
| 15 | Adobe | Utility / SaaS / Downloads | LIVE | 99.9 | 7 | 43 | 48 | 0 | 0 | 91 |
| 16 | Canva | Utility / SaaS / Downloads | LIVE | 0.0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 17 | The Guardian | News & Media | LIVE | 99.2 | 8 | 50 | 34 | 0 | 0 | 84 |
| 18 | NDTV | News & Media | LIVE | 99.9 | 9 | 57 | 27 | 0 | 1 | 84 |
| 19 | Wikipedia | Benign Control | LIVE | 99.6 | 7 | 75 | 37 | 0 | 0 | 112 |
| 20 | MDN Web Docs | Benign Control | LIVE | 97.5 | 5 | 10 | 5 | 0 | 0 | 15 |

## Per-Site Findings — Top 5 (Live Sites)

### 1. Amazon India — risk 100.0, 11 findings
- URL: https://www.amazon.in/s?k=wireless+headphones
- Components: text=138, ui=124, rules=14, opencv=0 (backend-only=276)
| # | Finding ID | Pattern Category | Title | Severity | Confidence | Detector/Stage |
|---|------------|------------------|-------|----------|------------|----------------|
| 1 | text_1dfe74f929 | sneaking_and_hidden_costs | Deceptive Copy (Sneaking And Hidden Costs) | high | 0.641 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 2 | text_0adb512145 | interface_interference | Deceptive Copy (Interface Interference) | medium | 0.61 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 3 | text_79e152c645 | misdirection | Deceptive Copy (Misdirection) | medium | 0.682 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 4 | text_07e4ddfd2d | obstruction | Deceptive Copy (Obstruction) | high | 0.635 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 5 | text_7ac8e9b86f | social_proof | Deceptive Copy (Social Proof) | low | 0.968 | Text NLP (TF-IDF Ensemble) + Text NLP (TF-IDF Ensemble) + UI Element GBT Model (stage_1_text) |

### 2. Flipkart — risk 100.0, 9 findings
- URL: https://www.flipkart.com/search?q=running+shoes
- Components: text=22, ui=51, rules=1, opencv=1 (backend-only=74)
| # | Finding ID | Pattern Category | Title | Severity | Confidence | Detector/Stage |
|---|------------|------------------|-------|----------|------------|----------------|
| 1 | text_ec11f58df8 | sneaking_and_hidden_costs | Deceptive Copy (Sneaking And Hidden Costs) | high | 0.668 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 2 | text_8c5f12ab01 | misdirection | Deceptive Copy (Misdirection) | medium | 0.711 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 3 | text_65bf304410 | interface_interference | Deceptive Copy (Interface Interference) | medium | 0.796 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 4 | text_59dabfcae9 | obstruction | Deceptive Copy (Obstruction) | high | 0.794 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 5 | text_709719e9ae | social_proof | Real-World Social Proof Phrasing | low | 0.9 | Text NLP (TF-IDF Ensemble) + DOM Structural & Pricing Rule Engine (stage_1_text) |

### 3. Myntra — risk 97.8, 6 findings
- URL: https://www.myntra.com/men-tshirts
- Components: text=44, ui=79, rules=0, opencv=0 (backend-only=123)
| # | Finding ID | Pattern Category | Title | Severity | Confidence | Detector/Stage |
|---|------------|------------------|-------|----------|------------|----------------|
| 1 | text_5200ba2a56 | sneaking_and_hidden_costs | Deceptive Copy (Sneaking And Hidden Costs) | high | 0.694 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 2 | text_bb82d38e39 | interface_interference | Deceptive Copy (Interface Interference) | medium | 0.524 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 3 | ui_ml_b50f2cb8a5 | forced_action | Interface Interference (Forced Action) | high | 0.565 | UI Element GBT Model (stage_2_ui) |
| 4 | ui_ml_5628d903b4 | sneaking_and_hidden_costs | Interface Interference (Sneaking And Hidden Costs) | high | 0.566 | UI Element GBT Model (stage_2_ui) |
| 5 | ui_ml_d6fe2e7c2e | non_deceptive | Interface Interference (Non Deceptive) | low | 0.592 | UI Element GBT Model (stage_2_ui) |

### 4. Ajio — risk 100.0, 9 findings
- URL: https://www.ajio.com/search/?text=sneakers
- Components: text=78, ui=156, rules=41, opencv=42 (backend-only=275)
| # | Finding ID | Pattern Category | Title | Severity | Confidence | Detector/Stage |
|---|------------|------------------|-------|----------|------------|----------------|
| 1 | text_ff3332ad53 | interface_interference | Deceptive Copy (Interface Interference) | medium | 0.569 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 2 | text_e3730e091e | sneaking_and_hidden_costs | Deceptive Copy (Sneaking And Hidden Costs) | high | 0.724 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 3 | text_9271b998ec | obstruction | Deceptive Copy (Obstruction) | high | 0.811 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 4 | text_f35cba4da1 | false_urgency | Deceptive Copy (False Urgency) | medium | 0.912 | Text NLP (TF-IDF Ensemble) + UI Element GBT Model (stage_1_text) |
| 5 | ui_rule_637b5ca3a6 | price_comparison_prevention | Deceptive Reference Pricing / Strikethrough Discount | medium | 0.939 | DOM Structural & Pricing Rule Engine + Visual Layout & Styling Engine (stage_2_ui) |

### 5. Booking.com — risk 99.9, 7 findings
- URL: https://www.booking.com
- Components: text=57, ui=20, rules=24, opencv=12 (backend-only=101)
| # | Finding ID | Pattern Category | Title | Severity | Confidence | Detector/Stage |
|---|------------|------------------|-------|----------|------------|----------------|
| 1 | text_38571580ed | sneaking_and_hidden_costs | Deceptive Copy (Sneaking And Hidden Costs) | high | 0.933 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 2 | text_dd28ebcae0 | interface_interference | Deceptive Copy (Interface Interference) | medium | 0.737 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 3 | text_696b7a99f3 | obstruction | Deceptive Copy (Obstruction) | high | 0.807 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 4 | text_e0b88c95cc | forced_action | Deceptive Copy (Forced Action) | high | 0.861 | Text NLP (TF-IDF Ensemble) + UI Element GBT Model (stage_1_text) |
| 5 | ui_rule_7e999fd180 | price_comparison_prevention | Deceptive Reference Pricing / Strikethrough Discount | medium | 0.8 | DOM Structural & Pricing Rule Engine (stage_2_ui) |

### 15. Adobe — risk 99.9, 7 findings
- URL: https://www.adobe.com/in/
- Components: text=43, ui=48, rules=0, opencv=0 (backend-only=91)
| # | Finding ID | Pattern Category | Title | Severity | Confidence | Detector/Stage |
|---|------------|------------------|-------|----------|------------|----------------|
| 1 | text_e7d80ffa31 | sneaking_and_hidden_costs | Deceptive Copy (Sneaking And Hidden Costs) | high | 0.795 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 2 | text_e0ea965a1b | forced_action | Deceptive Copy (Forced Action) | high | 0.881 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 3 | text_6cc6141f22 | interface_interference | Deceptive Copy (Interface Interference) | medium | 0.566 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 4 | text_a0631cc041 | obstruction | Deceptive Copy (Obstruction) | high | 0.799 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 5 | ui_ad_e5d108a6c0 | disguised_advertisements | Advertisement / Sponsored Content Unit | low | 0.82 | Dedicated Ad & Sponsored Content Engine (stage_2_ui) |

### 16. Canva — risk 0.0, 0 findings
- URL: https://www.canva.com
- Components: text=0, ui=0, rules=0, opencv=0 (backend-only=0)
- No findings detected.

### 17. The Guardian — risk 99.2, 8 findings
- URL: https://www.theguardian.com/international
- Components: text=50, ui=34, rules=0, opencv=0 (backend-only=84)
| # | Finding ID | Pattern Category | Title | Severity | Confidence | Detector/Stage |
|---|------------|------------------|-------|----------|------------|----------------|
| 1 | text_917cc9f18e | sneaking_and_hidden_costs | Deceptive Copy (Sneaking And Hidden Costs) | high | 0.502 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 2 | text_9e2f2c06d3 | interface_interference | Deceptive Copy (Interface Interference) | medium | 0.511 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 3 | text_a7a0dfda6b | social_proof | Deceptive Copy (Social Proof) | low | 0.596 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 4 | text_c14fc36281 | obstruction | Deceptive Copy (Obstruction) | high | 0.59 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 5 | ui_ad_722e025c8b | disguised_advertisements | Disguised Native Ad / Sponsored Unit | medium | 0.89 | Dedicated Ad & Sponsored Content Engine (stage_2_ui) |

### 18. NDTV — risk 99.9, 9 findings
- URL: https://www.ndtv.com
- Components: text=57, ui=27, rules=0, opencv=1 (backend-only=84)
| # | Finding ID | Pattern Category | Title | Severity | Confidence | Detector/Stage |
|---|------------|------------------|-------|----------|------------|----------------|
| 1 | text_c028e320db | sneaking_and_hidden_costs | Deceptive Copy (Sneaking And Hidden Costs) | high | 0.528 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 2 | text_99f211e4ed | obstruction | Deceptive Copy (Obstruction) | high | 0.603 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 3 | text_9f4d7bcc2e | interface_interference | Deceptive Copy (Interface Interference) | medium | 0.878 | Text NLP (TF-IDF Ensemble) + UI Element GBT Model (stage_1_text) |
| 4 | text_503b679636 | misdirection | Deceptive Copy (Misdirection) | medium | 0.941 | Text NLP (TF-IDF Ensemble) + Dedicated Ad & Sponsored Content Engine (stage_1_text) |
| 5 | ui_ad_b7900e3c95 | disguised_advertisements | Disguised Native Ad / Sponsored Unit | medium | 0.89 | Dedicated Ad & Sponsored Content Engine (stage_2_ui) |

### 19. Wikipedia — risk 99.6, 7 findings
- URL: https://en.wikipedia.org/wiki/Dark_pattern
- Components: text=75, ui=37, rules=0, opencv=0 (backend-only=112)
| # | Finding ID | Pattern Category | Title | Severity | Confidence | Detector/Stage |
|---|------------|------------------|-------|----------|------------|----------------|
| 1 | text_7357149567 | obstruction | Deceptive Copy (Obstruction) | high | 0.681 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 2 | text_08713f7d16 | interface_interference | Deceptive Copy (Interface Interference) | medium | 0.556 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 3 | text_cdc4832aab | sneaking_and_hidden_costs | Deceptive Copy (Sneaking And Hidden Costs) | high | 0.51 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 4 | text_32847fee9c | forced_action | Deceptive Copy (Forced Action) | high | 0.5 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 5 | text_425118b8eb | misdirection | Deceptive Copy (Misdirection) | medium | 0.588 | Text NLP (TF-IDF Ensemble) (stage_1_text) |

### 20. MDN Web Docs — risk 97.5, 5 findings
- URL: https://developer.mozilla.org/en-US/docs/Web/API
- Components: text=10, ui=5, rules=0, opencv=0 (backend-only=15)
| # | Finding ID | Pattern Category | Title | Severity | Confidence | Detector/Stage |
|---|------------|------------------|-------|----------|------------|----------------|
| 1 | text_b705a58792 | forced_action | Deceptive Copy (Forced Action) | high | 0.538 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 2 | text_05f81675cf | sneaking_and_hidden_costs | Deceptive Copy (Sneaking And Hidden Costs) | high | 0.657 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 3 | text_602aaab455 | obstruction | Deceptive Copy (Obstruction) | high | 0.518 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 4 | ui_ml_48f71af713 | sneaking_and_hidden_costs | Interface Interference (Sneaking And Hidden Costs) | high | 0.692 | UI Element GBT Model (stage_2_ui) |
| 5 | ui_ml_b7eb520877 | non_deceptive | Interface Interference (Non Deceptive) | low | 0.574 | UI Element GBT Model (stage_2_ui) |

## Top 5 Findings Overall (All Sites)

| # | Site | Pattern Category | Title | Severity | Confidence | Detector/Stage |
|---|------|------------------|-------|----------|------------|----------------|
| 1 | Booking.com | sneaking_and_hidden_costs | Deceptive Copy (Sneaking And Hidden Costs) | high | 0.933 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 2 | Adobe | forced_action | Deceptive Copy (Forced Action) | high | 0.881 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 3 | Booking.com | forced_action | Deceptive Copy (Forced Action) | high | 0.861 | Text NLP (TF-IDF Ensemble) + UI Element GBT Model (stage_1_text) |
| 4 | Ajio | obstruction | Deceptive Copy (Obstruction) | high | 0.811 | Text NLP (TF-IDF Ensemble) (stage_1_text) |
| 5 | Booking.com | obstruction | Deceptive Copy (Obstruction) | high | 0.807 | Text NLP (TF-IDF Ensemble) (stage_1_text) |

## Outputs

- `live_20_sites_detailed.csv` — per-site raw metrics and component counts (backend-only).
- `component_ablation_v3.csv` — per-component detection contribution; OpenCV Visual flagged as excluded from backend-only.