# Ethical Eye: Probability Calibration & Risk Scoring Report

## Overview
Probability calibration ensures that model confidence scores reflect empirical true likelihoods rather than arbitrary saturations.

## Calibration Metrics (Test Set)
- **Classical Text Baseline Brier Score**: `0.1659`
- **Classical Text Baseline Expected Calibration Error (ECE)**: `0.0283`
- **UI-Element Classifier Brier Score**: `0.1405`
- **UI-Element Classifier ECE**: `0.0380`

## Interpretation of Confidence Values
- An ECE below `0.05` demonstrates that the classifier is well-calibrated across confidence bins.
- When the fused detector outputs a confidence of `0.85`, approximately 85% of such patterns correspond to true deceptive designs.

## Risk Score Calibration (0 to 100)
Page-level risk is not a naive linear count of detected patterns. Instead:
1. Each finding's severity contributes a calibrated weight (Low = 10, Medium = 25, High = 45).
2. Scores are modulated by confidence.
3. A cross-category diversity penalty is applied if multiple distinct dark pattern categories appear on the same page.
4. Thresholds:
   - `0 - 25`: Green (Low Risk)
   - `26 - 65`: Yellow (Moderate Risk)
   - `66 - 100`: Red (High Risk)
