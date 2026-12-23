# Per-Website Metrics (v3.0)

| Site | Class | Control | GT Patterns | Pred Findings | Acc | Prec | Rec | F1 | ROC-AUC | Latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| amazon_in_product_01 | e_commerce | False | false_scarcity, false_urgency, sneaking_and_hidden_costs | 3 | 0.8889 | 1.0 | 0.75 | 0.8571 | 0.875 | 3.48 |
| flipkart_product_01 | e_commerce | False | bait_and_switch, false_scarcity, false_urgency | 2 | 0.7778 | 1.0 | 0.5 | 0.6667 | 0.75 | 2.54 |
| myntra_apparel_01 | e_commerce | False | false_urgency, intermediate_currency | 1 | 0.75 | 1.0 | 0.3333 | 0.5 | 0.6667 | 2.06 |
| ajio_fashion_01 | e_commerce | False | false_urgency, price_comparison_prevention | 2 | 0.875 | 1.0 | 0.6667 | 0.8 | 0.8333 | 2.22 |
| makemytrip_hotel_01 | travel_booking | False | false_urgency, hidden_fees, social_proof | 2 | 0.7778 | 1.0 | 0.5 | 0.6667 | 0.75 | 3.13 |
| booking_com_hotel_01 | travel_booking | False | false_scarcity, false_urgency, social_proof | 3 | 0.8889 | 1.0 | 0.75 | 0.8571 | 0.875 | 3.2 |
| goibibo_flight_01 | travel_booking | False | false_urgency, pre_selected_options | 2 | 0.875 | 1.0 | 0.6667 | 0.8 | 0.8333 | 3.69 |
| irctc_train_01 | travel_booking | False | hidden_fees | 0 | 0.8333 | 0.0 | 0.0 | 0.0 | 0.5 | 2.02 |
| coursera_course_01 | education | False | auto_renewal_fine_print | 1 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 2.03 |
| udemy_course_01 | education | False | false_urgency, price_comparison_prevention | 2 | 0.875 | 1.0 | 0.6667 | 0.8 | 0.8333 | 3.3 |
| byjus_learning_01 | education | False | none | 0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.5 | 1.07 |
| wikipedia_org_article_01 | education | True | none | 0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.5 | 1.34 |
| groww_invest_01 | finance_fintech | False | intermediate_currency, pre_selected_options | 1 | 0.8571 | 1.0 | 0.5 | 0.6667 | 0.75 | 2.44 |
| policybazaar_insurance_01 | finance_fintech | False | hidden_fees, pre_selected_options | 1 | 0.8571 | 1.0 | 0.5 | 0.6667 | 0.75 | 2.27 |
| cred_club_01 | finance_fintech | False | intermediate_currency | 0 | 0.8333 | 0.0 | 0.0 | 0.0 | 0.5 | 1.27 |
| rbi_org_in_01 | finance_fintech | True | none | 0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.5 | 1.1 |
| adobe_creative_01 | utility_saas_downloads | False | auto_renewal_fine_print, obstruction | 2 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 2.52 |
| canva_design_01 | utility_saas_downloads | False | pre_selected_options | 1 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 2.11 |
| softonic_download_01 | utility_saas_downloads | False | disguised_advertisements | 1 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.98 |
| developer_mozilla_org_01 | utility_saas_downloads | True | none | 0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.5 | 1.28 |
| ndtv_news_01 | news_media | False | disguised_advertisements | 1 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 2.25 |
| timesofindia_news_01 | news_media | False | disguised_advertisements, false_urgency | 2 | 0.875 | 1.0 | 0.6667 | 0.8 | 0.8333 | 3.61 |
| theguardian_com_news_01 | news_media | True | none | 0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.5 | 1.43 |
| bbc_com_news_01 | news_media | True | none | 0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.5 | 1.37 |
