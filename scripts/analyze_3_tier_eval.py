import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "documentation" / "v3" / "tier_eval" / "results_raw.jsonl"
OUT = ROOT / "documentation" / "v3" / "tier_eval"
SEV_ORDER = ["HIGH", "MODERATE", "OKAY"]


def load_records(path):
    recs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except Exception:
                continue
    return recs


def binary_metrics(df, label_col="expected_level", pred_col="predicted_level"):
    y_true = df[label_col].isin(["HIGH", "MODERATE"])
    y_pred = df[pred_col].isin(["HIGH", "MODERATE"])
    tp = int((y_true & y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) else 0
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    spec = tn / (tn + fp) if (tn + fp) else 0
    fpr = fp / (fp + tn) if (fp + tn) else 0
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "specificity": spec, "fpr": fpr, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def main():
    if not RESULTS.exists():
        print("No results_raw.jsonl found — run scripts/run_3_tier_eval.py first")
        return
    records = load_records(RESULTS)
    if not records:
        print("results_raw.jsonl is empty — run scripts/run_3_tier_eval.py first")
        return

    OUT.mkdir(parents=True, exist_ok=True)

    all_recs = records
    valid = [r for r in all_recs if r.get("source_type") != "ERROR"]

    # 1. all_sites_actual_vs_product.csv
    rows = []
    for r in all_recs:
        rb = r.get("rule_based_summary") if isinstance(r.get("rule_based_summary"), dict) else None
        rule_ids = "|".join(str(x) for x in (rb or {}).get("rule_ids", []) if x is not None)
        rows.append({
            "idx": r.get("idx"),
            "level": r.get("level"),
            "class_code": r.get("class_code"),
            "class_name": r.get("class_name"),
            "name": r.get("name"),
            "url": r.get("url"),
            "expected_level": r.get("expected_level"),
            "predicted_level": r.get("predicted_level"),
            "level_match": r.get("level_match"),
            "source_type": r.get("source_type"),
            "risk_score": r.get("risk_score"),
            "rules_ms": r.get("rules_ms"),
            "text_ms": r.get("text_ms"),
            "ui_ms": r.get("ui_ms"),
            "opencv_ms": r.get("opencv_ms"),
            "total_backend_ms": r.get("total_backend_ms"),
            "fusion_final_count": r.get("fusion_final_count"),
            "top_categories": "|".join(r.get("top_categories") or []),
            "top_3_evidence_snippets": " || ".join(r.get("top_3_evidence_snippets") or []),
            "rule_ids": rule_ids,
            "error": r.get("error"),
        })
    pd.DataFrame(rows).to_csv(OUT / "all_sites_actual_vs_product.csv", index=False)

    # 2. class_summary_metrics.csv
    vdf = pd.DataFrame(valid)
    class_rows = []
    for code, g in vdf.groupby("class_code"):
        cats = []
        for tc in g.get("top_categories", []):
            if isinstance(tc, list):
                cats.extend(tc)
        cat_counts = Counter(cats)
        top_cats = [c for c, _ in cat_counts.most_common(3)]
        while len(top_cats) < 3:
            top_cats.append(None)
        class_rows.append({
            "class_code": code,
            "class_name": g["class_name"].iloc[0] if "class_name" in g else None,
            "level": g["level"].iloc[0] if "level" in g else None,
            "expected_level": g["expected_level"].iloc[0] if "expected_level" in g else None,
            "n_sites": len(g),
            "n_live": int((g["source_type"] == "LIVE").sum()) if "source_type" in g else 0,
            "n_html_fixture": int((g["source_type"] == "HTML_FIXTURE").sum()) if "source_type" in g else 0,
            "mean_risk_score": g["risk_score"].mean() if "risk_score" in g else None,
            "median_risk_score": g["risk_score"].median() if "risk_score" in g else None,
            "min_risk_score": g["risk_score"].min() if "risk_score" in g else None,
            "max_risk_score": g["risk_score"].max() if "risk_score" in g else None,
            "mean_total_backend_ms": g["total_backend_ms"].mean() if "total_backend_ms" in g else None,
            "exact_match_count": int((g["level_match"] == "EXACT").sum()) if "level_match" in g else 0,
            "over_predicted": int((g["level_match"] == "OVER_PREDICTED").sum()) if "level_match" in g else 0,
            "under_predicted": int((g["level_match"] == "UNDER_PREDICTED").sum()) if "level_match" in g else 0,
            "top_category_1": top_cats[0],
            "top_category_2": top_cats[1],
            "top_category_3": top_cats[2],
        })
    pd.DataFrame(class_rows).to_csv(OUT / "class_summary_metrics.csv", index=False)

    # 3. component_contribution_by_level.csv
    comp_rows = []
    for lvl, g in vdf.groupby("level"):
        def firing_pct(col):
            if col not in g:
                return 0.0
            return float((g[col].fillna(0) > 0).mean() * 100)
        comp_rows.append({
            "level": lvl,
            "n_sites": len(g),
            "rules_firing_pct": firing_pct("rules_count"),
            "text_ml_firing_pct": firing_pct("text_ml_count"),
            "ui_gbdt_firing_pct": firing_pct("ui_gbdt_count"),
            "opencv_firing_pct": firing_pct("opencv_signals"),
            "mean_rules_ms": g["rules_ms"].mean() if "rules_ms" in g else None,
            "mean_text_ms": g["text_ms"].mean() if "text_ms" in g else None,
            "mean_ui_ms": g["ui_ms"].mean() if "ui_ms" in g else None,
            "mean_opencv_ms": g["opencv_ms"].mean() if "opencv_ms" in g else None,
            "mean_total_backend_ms": g["total_backend_ms"].mean() if "total_backend_ms" in g else None,
        })
    pd.DataFrame(comp_rows).to_csv(OUT / "component_contribution_by_level.csv", index=False)

    # Charts
    cm = pd.crosstab(vdf["expected_level"], vdf["predicted_level"]).reindex(index=SEV_ORDER, columns=SEV_ORDER, fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(SEV_ORDER); ax.set_yticklabels(SEV_ORDER)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("3x3 Severity Confusion Matrix")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(cm.values[i, j]), ha="center", va="center")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix_3x3.png", dpi=120)
    plt.close(fig)

    levels_sorted = sorted(vdf["level"].astype(str).unique()) if "level" in vdf else []
    data = [vdf[vdf["level"].astype(str) == l]["risk_score"].dropna().values for l in levels_sorted]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(data, tick_labels=levels_sorted)
    ax.set_xlabel("Level"); ax.set_ylabel("risk_score")
    ax.set_title("Risk Score by Level")
    fig.tight_layout()
    fig.savefig(OUT / "risk_distribution_by_level.png", dpi=120)
    plt.close(fig)

    comp_df = pd.read_csv(OUT / "component_contribution_by_level.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(comp_df))
    ax.bar([i - 0.3 for i in x], comp_df["rules_firing_pct"], width=0.15, label="rules")
    ax.bar([i - 0.15 for i in x], comp_df["text_ml_firing_pct"], width=0.15, label="text_ml")
    ax.bar([i + 0.0 for i in x], comp_df["ui_gbdt_firing_pct"], width=0.15, label="ui_gbdt")
    ax.bar([i + 0.15 for i in x], comp_df["opencv_firing_pct"], width=0.15, label="opencv")
    ax.set_xticks(list(x)); ax.set_xticklabels(comp_df["level"].astype(str))
    ax.set_ylabel("Firing %"); ax.set_title("Component Firing by Level")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "component_firing_by_level.png", dpi=120)
    plt.close(fig)

    total = len(vdf)
    diag = sum(cm.values[i, i] for i in range(3))
    exact_acc = diag / total if total else 0
    sev_idx = {s: i for i, s in enumerate(SEV_ORDER)}
    tol = 0
    for _, r in vdf.iterrows():
        if abs(sev_idx.get(r["expected_level"], 0) - sev_idx.get(r["predicted_level"], 0)) <= 1:
            tol += 1
    tol_acc = tol / total if total else 0
    high_actual = vdf[vdf["expected_level"] == "HIGH"]
    severe_miss = (high_actual["predicted_level"] == "OKAY").sum() / len(high_actual) if len(high_actual) else 0
    okay_actual = vdf[vdf["expected_level"] == "OKAY"]
    false_alarm = okay_actual["predicted_level"].isin(["HIGH", "MODERATE"]).sum() / len(okay_actual) if len(okay_actual) else 0

    # 4. Binary detection metrics: LIVE only and LIVE + DATASET_REF
    live_df = vdf[vdf["source_type"] == "LIVE"]
    binary_live = binary_metrics(live_df)
    binary_all = binary_metrics(vdf)

    # 5. Error analysis: top-10 FN and top-10 FP sorted by risk_score desc
    def rule_ids_of(r):
        rb = r.get("rule_based_summary")
        if isinstance(rb, dict):
            return "|".join(str(x) for x in rb.get("rule_ids", []) if x is not None)
        return ""

    fns = vdf[vdf["expected_level"].isin(["HIGH", "MODERATE"]) & (vdf["predicted_level"] == "OKAY")].copy()
    fns = fns.sort_values("risk_score", ascending=False, na_position="last").head(10)
    fns_rows = []
    for rank, (_, r) in enumerate(fns.iterrows(), 1):
        br = r.get("block_reason")
        if br or r.get("source_type") == "DATASET_REF":
            reason = "bot wall / dataset fallback"
        elif pd.notna(r.get("risk_score")) and r.get("risk_score") < 10:
            reason = "threshold"
        elif r.get("fusion_final_count") == 0:
            reason = "rule gap"
        else:
            reason = "DOM extraction / model gap"
        fns_rows.append({
            "type": "FN", "rank": rank, "idx": r.get("idx"), "name": r.get("name"), "url": r.get("url"),
            "expected_level": r.get("expected_level"), "predicted_level": r.get("predicted_level"),
            "risk_score": r.get("risk_score"), "reason": reason, "evidence": "", "rule_ids": rule_ids_of(r),
        })

    fps = vdf[(vdf["expected_level"] == "OKAY") & vdf["predicted_level"].isin(["HIGH", "MODERATE"])].copy()
    fps = fps.sort_values("risk_score", ascending=False, na_position="last").head(10)
    fps_rows = []
    for rank, (_, r) in enumerate(fps.iterrows(), 1):
        evidence = " || ".join(r.get("top_3_evidence_snippets") or [])
        fps_rows.append({
            "type": "FP", "rank": rank, "idx": r.get("idx"), "name": r.get("name"), "url": r.get("url"),
            "expected_level": r.get("expected_level"), "predicted_level": r.get("predicted_level"),
            "risk_score": r.get("risk_score"), "reason": "", "evidence": evidence, "rule_ids": rule_ids_of(r),
        })

    err_df = pd.DataFrame(fns_rows + fps_rows, columns=["type", "rank", "idx", "name", "url", "expected_level", "predicted_level", "risk_score", "reason", "evidence", "rule_ids"])
    err_df.to_csv(OUT / "error_analysis.csv", index=False)

    print("=== 3-Tier Eval Analysis ===")
    print(f"Total valid records: {total}")
    print(f"Exact Tier Accuracy: {exact_acc:.4f}")
    print(f"+-1 Tolerance: {tol_acc:.4f}")
    print(f"Severe Miss Rate: {severe_miss:.4f}")
    print(f"False Alarm Rate: {false_alarm:.4f}")

    print("\n=== Binary Detection Metrics (Deceptive = HIGH/MODERATE, Clean = OKAY) ===")
    for name, bm in [("LIVE only", binary_live), ("LIVE + HTML_FIXTURE", binary_all)]:
        n = bm["tp"] + bm["tn"] + bm["fp"] + bm["fn"]
        print(f"{name}: n={n} acc={bm['accuracy']:.4f} prec={bm['precision']:.4f} rec={bm['recall']:.4f} "
              f"f1={bm['f1']:.4f} spec={bm['specificity']:.4f} fpr={bm['fpr']:.4f} "
              f"(tp={bm['tp']} tn={bm['tn']} fp={bm['fp']} fn={bm['fn']})")

    print("\n=== Risk-Score Calibration Check ===")
    cal_targets = {"HIGH": (66, 100), "MODERATE": (26, 65), "OKAY": (0, 25)}
    for lvl in SEV_ORDER:
        sub = vdf[vdf["expected_level"] == lvl]
        lo, hi = cal_targets[lvl]
        if len(sub):
            mean_rs = sub["risk_score"].mean()
            status = "OK" if lo <= mean_rs <= hi else "OFF-TARGET"
            print(f"{lvl}: mean risk_score = {mean_rs:.2f} (target {lo}-{hi}) {status} (n={len(sub)})")
        else:
            print(f"{lvl}: no records (target {lo}-{hi})")

    print("\n=== Dataset Comparative Baseline ===")
    split_files = {
        "test.parquet": ROOT / "datasets" / "splits" / "test.parquet",
        "ui_elements_test.parquet": ROOT / "datasets" / "splits" / "ui_elements_test.parquet",
    }
    for label, p in split_files.items():
        if p.exists():
            d = pd.read_parquet(p)
            dist = d["is_deceptive"].value_counts().to_dict() if "is_deceptive" in d else {}
            print(f"{label}: rows={len(d)} label_distribution={dict(sorted(dist.items()))}")
        else:
            print(f"{label}: not found")
    print("Domain shift explanation: The tier-eval set mixes LIVE crawls and DATASET_REF fallbacks drawn from")
    print("dark-pattern page corpora, whereas test.parquet contains full page-level samples (N=4,115) and")
    print("ui_elements_test.parquet contains element-level samples (N=26,821) with different granularity and")
    print("label balance. Page-level is_deceptive prevalence may differ from element-level prevalence and from")
    print("the tier eval's three-way severity mix, so absolute binary metrics are not directly comparable across")
    print("splits; they indicate directional agreement only.")

    print("Outputs written to", OUT)


if __name__ == "__main__":
    main()
