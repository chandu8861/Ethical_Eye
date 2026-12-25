import json
import pandas as pd
import numpy as np

records = []
with open(r'C:\Users\chand\Projects\Ethical_Eye\documentation\v3\tier_eval\results_raw.jsonl', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            records.append(json.loads(line))

level_order = {"OKAY": 0, "MODERATE": 1, "HIGH": 2}

# Confusion matrix
cm = np.zeros((3, 3), dtype=int)
for r in records:
    actual = level_order.get(r.get("expected_level"), 0)
    pred = level_order.get(r.get("predicted_level"), 0)
    cm[actual, pred] += 1

print("=== 3x3 Confusion Matrix ===")
print("Rows=Actual, Cols=Pred (OKAY=0,MODERATE=1,HIGH=2)")
print(cm)
print()

diag = np.trace(cm)
total = cm.sum()
exact_acc = diag / total
print(f"Exact Tier Accuracy: {exact_acc:.4f} ({diag}/{total})")

# Severe miss rate: HIGH->OKAY
high_actual = cm[2, :]
severe_miss = high_actual[0] / high_actual.sum() if high_actual.sum() else 0
print(f"Severe Miss Rate (HIGH->OKAY): {severe_miss:.4f} ({high_actual[0]}/{high_actual.sum()})")

# False alarm rate: OKAY->HIGH/MODERATE
okay_actual = cm[0, :]
false_alarm = (okay_actual[1] + okay_actual[2]) / okay_actual.sum() if okay_actual.sum() else 0
print(f"False Alarm Rate (OKAY->HIGH/MOD): {false_alarm:.4f} ({int(okay_actual[1]+okay_actual[2])}/{okay_actual.sum()})")

# Per-level
print("\n=== Per-Level Breakdown ===")
levels = [1, 2, 3]
level_names = {1: "HIGH", 2: "MODERATE", 3: "OKAY"}
level_expected = {1: "HIGH", 2: "MODERATE", 3: "OKAY"}
for lvl in levels:
    lr = [r for r in records if int(r.get("level", 0)) == lvl]
    risks = [r.get("risk_score", 0) for r in lr]
    exact = sum(1 for r in lr if r.get("level_match") == "EXACT")
    over = sum(1 for r in lr if r.get("level_match") == "OVER_PREDICTED")
    under = sum(1 for r in lr if r.get("level_match") == "UNDER_PREDICTED")
    mean_risk = np.mean(risks) if risks else 0
    print(f"Level {lvl} ({level_expected[lvl]}): n={len(lr)} mean_risk={mean_risk:.1f} exact={exact} over={over} under={under}")

# Component firing
print("\n=== Component Firing ===")
opencv_fire = sum(1 for r in records if r.get("opencv_signals", 0) > 0)
ui_gbdt_fire = sum(1 for r in records if r.get("ui_gbdt_count", 0) > 0)
rules_fire = sum(1 for r in records if r.get("rules_count", 0) > 0)
print(f"OpenCV firing sites: {opencv_fire}/93")
print(f"UI GBT firing sites: {ui_gbdt_fire}/93")
print(f"Rules firing sites: {rules_fire}/93")
