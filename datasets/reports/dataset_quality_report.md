# Ethical Eye Dataset Quality and Provenance Report

## Executive Summary
This report summarizes the data discovery, processing, normalization, and quality checks performed for the Ethical Eye dark pattern detection system.

- **Total Processed Text Samples**: 28179 (Cleaned, deduplicated, leakage-resistant)
- **Total Processed UI Element Samples**: 178554 (Parsed from 10713 web pages)
- **Total Visual Screenshots Inventory**: 1805 screenshots
- **Taxonomy Normalization**: All raw annotations mapped to 12 unified categories.

## Source Datasets and Provenance

### 1. EC-DarkPattern / Mathur et al. (`dataset.tsv`)
- **Source**: Princeton University dark pattern corpus (Mathur et al., 2019)
- **Total Raw Records**: 2356
- **Binary Distribution**: {1: 1178, 0: 1178} (50% deceptive, 50% non-deceptive)
- **Categories**: Urgency (210), Scarcity (418), Social Proof (312), Misdirection (195), Obstruction (27), Sneaking (12), Forced Action (4), Not Dark Pattern (1178).

### 2. WIPI Synthetic UI Elements (`WIPI/deceptive_patterns_synthetic`)
- **Source**: Hugging Face dataset `WIPI/deceptive_patterns_synthetic`
- **Total Pages Processed**: 10713
- **Total UI Elements Extracted**: 178554
- **Structured Features Extracted**:
  - Element text and type (`button`, `text`, `input`, etc.)
  - Spatial coordinates: `x1`, `y1`, `x2`, `y2`, `width`, `height`, `area`
  - Typography: `font_size`
  - Visual styling: `fg_r`, `fg_g`, `fg_b`, `bg_r`, `bg_g`, `bg_b`
- **Zero Target Leakage**: Input features strictly exclude the ground-truth label, subtype, and target explanations.
- **Published Test Split Note**: The published Hugging Face test split contained only 2 rows. As instructed, proper group-separated train, validation, and test splits were created by domain.

### 3. ContextRico-DP (`ContextRico-DP.zip`)
- **Status**: 1,524 Mobile screenshots and 51 Web screenshots successfully extracted and cataloged under `datasets/raw/context_rico_dp/images/`.
- **Zenodo Record 15036779 Note**: Automated retrieval of supplementary annotation files (`groundtrue.json`, `DPfeatures.xlsx`, `correction.xlsx`) encountered HTTP 403 Forbidden ("Access restricted due to unusual traffic") from Zenodo's anti-bot protection.
- **Methodological Handling**: In accordance with the Master Prompt instructions ("If the dataset lacks usable visual labels, document the limitation and do not pretend a supervised visual classifier has been trained"), screenshot images are cataloged in `visual_samples.parquet`. The vision inference pipeline operates via zero-shot CLIP and UI-grounded rules rather than claiming an unverified supervised detector.

### 4. Real-UI Dataset (`egnch/real-ui`)
- **Source**: Hugging Face dataset `egnch/real-ui` (MIT License)
- **Total Records**: 230 web UI screenshots annotated with bounding boxes and 6 UI element classes.

## Unified Taxonomy and Label Mapping

| Raw Category | Unified Taxonomy Category | Description |
|---|---|---|
| Urgency | `false_urgency` | Artificial deadlines, countdown timers, expiring offers |
| Scarcity | `false_scarcity` | Low-stock warnings, high-demand claims |
| Social Proof | `social_proof` | Activity notifications, testimonial claims, popularity cues |
| Sneaking | `sneaking_and_hidden_costs` | Undisclosed fees, pre-checked add-ons, disguised subscriptions |
| Forced Action | `forced_action` | Required newsletter signup, forced account creation |
| Obstruction | `obstruction` | Hard-to-cancel flows, complicated opt-out steps |
| Misdirection | `misdirection` | Deceptive visual hierarchy, asymmetric button designs |
| Interface Interference | `interface_interference` | Confirmshaming, visual nudges, hidden options |
| Non-Deceptive / Not Dark Pattern | `non_deceptive` | Standard, transparent web UI elements |

## Cleansing, Validation, and Leakage Prevention
1. **Deduplication**: Exact text duplicates removed from text baseline while logging original sources in `duplicate_report.csv`.
2. **Group Separation**: All splits are partitioned strictly by domain/website group (`domain` / `page_id`) to ensure no element or text leaks between train, validation, and test partitions.
3. **Traceability**: Every record retains original `source`, `domain`, and identifier.
