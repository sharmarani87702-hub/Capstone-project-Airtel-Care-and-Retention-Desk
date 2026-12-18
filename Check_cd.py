"""Compares Part C and Part D outputs with the acceptance criteria. Prints OK / FAIL per line."""
import json
from pathlib import Path

import pandas as pd

O = Path("outputs")


def show(label, ok):
    print(("OK    " if ok else "FAIL  ") + label)


def near(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def section(name):
    print(f"\n=== {name} ===")


def safe(fn):
    try:
        fn()
    except Exception as e:                      # a missing file or column shows up as one FAIL line
        show(f"{fn.__name__} could not run: {type(e).__name__}: {e}", False)


def part_c_describe():
    d = dict(pd.read_csv(O / "descriptives.csv").values)
    show("n 3492", int(d["n"]) == 3492)
    for k, v, tol in [("mean", 26.07, .01), ("median", 21.9, .01), ("std_sample", 16.71, .01),
                      ("std_population", 16.70, .01), ("skew", 2.06, .03), ("q1", 14.9, .01), ("q3", 32.9, .01)]:
        show(f"{k} {v}", near(d[k], v, tol))
    o = pd.read_csv(O / "outliers.csv")
    counts = list(o["count"])
    show("outliers 254 / 160 / 34 / 64", counts == [254, 160, 34, 64])


def part_c_sampling():
    s = pd.read_csv(O / "sampling.csv").set_index("method")
    show("srs n 400", s.loc["srs", "n"] == 400)
    show("stratified n 395-405", 395 <= s.loc["stratified", "n"] <= 405)
    show("convenience n 400, error >= 2.0, tvd >= 0.8",
         s.loc["convenience", "n"] == 400 and s.loc["convenience", "mean_error"] >= 2.0
         and s.loc["convenience", "city_tvd"] >= 0.8)
    show("stratified tvd <= 0.01", s.loc["stratified", "city_tvd"] <= 0.01)
    c = json.loads((O / "clt.json").read_text())
    show("theoretical_se 2.36", near(c["theoretical_se"], 2.36, .01))
    show("empirical sd 2.2-2.6", 2.2 <= c["empirical_sd_of_means"] <= 2.6)
    show("ratio 0.9-1.1", 0.9 <= c["ratio"] <= 1.1)
    show("skew of means closer to 0", abs(c["skew_of_means"]) < abs(c["skew_of_population"]))


def part_c_tests():
    h = pd.read_csv(O / "hypothesis_tests.csv").set_index("test_id")
    show("T1", near(h.loc["T1", "statistic"], 7.30, .01) and h.loc["T1", "df"] == 3491
         and h.loc["T1", "decision"] == "reject_H0" and h.loc["T1", "p_value"] < 1e-3)
    show("T2", near(h.loc["T2", "statistic"], -1.34, .01) and h.loc["T2", "df"] == 3490
         and 0.10 <= h.loc["T2", "p_value"] <= 0.30 and h.loc["T2", "decision"] == "fail_to_reject_H0")
    show("T3", near(h.loc["T3", "statistic"], 4.82, .01) and h.loc["T3", "df"] == 29
         and h.loc["T3", "decision"] == "reject_H0" and h.loc["T3", "p_value"] < 1e-3)
    show("T4", near(h.loc["T4", "statistic"], 12.38, .05) and h.loc["T4", "df"] == 3
         and h.loc["T4", "p_value"] < 1e-6 and h.loc["T4", "decision"] == "reject_H0")
    show("T5", near(h.loc["T5", "statistic"], 42.39, .05) and h.loc["T5", "df"] == 6
         and h.loc["T5", "p_value"] < 1e-5 and h.loc["T5", "decision"] == "reject_H0")
    ci = pd.read_csv(O / "confidence_intervals.csv").set_index("city")
    for c, n, lo, hi in [("Bengaluru", 602, 22.35, 24.74), ("Delhi", 651, 24.49, 27.20),
                         ("Hyderabad", 397, 28.19, 32.06), ("Mumbai", 571, 24.57, 27.10)]:
        show(f"CI {c}", ci.loc[c, "n"] == n and near(ci.loc[c, "ci_low"], lo, .05) and near(ci.loc[c, "ci_high"], hi, .05))
    e = pd.read_csv(O / "error_rates.csv")
    bands = {(24, 40): (.04, .09), (28, 40): (.20, .32), (24, 160): (.04, .07), (28, 160): (.85, .93)}
    for _, row in e.iterrows():
        lo, hi = bands[(int(row["true_mean"]), int(row["sample_size"]))]
        show(f"error rate ({int(row['true_mean'])}, {int(row['sample_size'])}) = {row['rejection_rate']}",
             lo <= row["rejection_rate"] <= hi)


def part_d_basic():
    b = json.loads((O / "split_and_baseline.json").read_text())
    exp = {"train_rows": 1910, "test_rows": 478, "train_churners": 265, "test_churners": 66,
           "lazy_recall": 0, "smote_train_rows": 3290, "smote_train_churners": 1645}
    show("split_and_baseline counts", all(b[k] == v for k, v in exp.items()))
    show("lazy_accuracy 0.8619", near(b["lazy_accuracy"], 0.8619, .0001))
    s = pd.read_csv(O / "leakage_scan.csv").set_index("feature")
    ref = {"retention_offer_declined": .923, "cancellation_reason": 1.0, "usage_change_pct": .723,
           "tickets_90d": .706, "monthly_charges_inr": .683, "support_calls_30d": .664, "tenure_months": .639,
           "high_priority_tickets": .598, "usage_3m_avg_gb": .602, "autopay": .558, "avg_resolution_hours": .515}
    show("leakage_scan 11 rows", len(s) == 11)
    for f, v in ref.items():
        flagged = f in ("retention_offer_declined", "cancellation_reason")
        show(f"leakage {f} {v}", f in s.index and near(s.loc[f, "single_feature_auc"], v, .005)
             and bool(s.loc[f, "flagged"]) == flagged)
    m = pd.read_csv(O / "leakage_model_comparison.csv").set_index("variant")
    show("clean auc 0.84-0.88", 0.84 <= m.loc["clean", "test_auc"] <= 0.88)
    show("with_leaks auc >= 0.99", m.loc["with_leaks", "test_auc"] >= 0.99)
    show("with_leaks largest >= 10 x median of others",
         m.loc["with_leaks", "largest_abs_coefficient"] >= 10 * m.loc["with_leaks", "median_abs_other_coefficients"])


def part_d_models():
    m = pd.read_csv(O / "model_comparison.csv").set_index("model")
    ref = {"lr": (.545, .878, .902), "knn_k3": (.382, .735, .921), "knn_k5": (.355, .766, .906),
           "knn_k7": (.322, .783, .899), "knn_k9": (.323, .797, .892), "knn_k11": (.317, .814, .890),
           "knn_k7_manhattan": (.376, .789, .900), "dt_entropy": (.432, .671, 1.0), "dt_gini": (.432, .672, 1.0),
           "dt_entropy_d4": (.403, .790, .900), "rf_10": (.455, .807, .986), "rf_20": (.441, .824, .995),
           "rf_50": (.445, .841, .999), "rf_100": (.468, .851, 1.0), "gb_lr0.1": (.518, .870, .944),
           "gb_lr0.5": (.476, .837, .998)}
    show("model_comparison 16 rows", len(m) == 16)
    for name, (f1, auc, tr) in ref.items():
        ok = name in m.index and near(m.loc[name, "cv_f1_mean"], f1, .02) and near(
            m.loc[name, "cv_auc_mean"], auc, .02) and near(m.loc[name, "train_accuracy_mean"], tr, .02)
        show(f"model {name}", ok)
    show("lr has the highest cv_auc", m["cv_auc_mean"].idxmax() == "lr")
    i = pd.read_csv(O / "imbalance_comparison.csv").set_index("strategy")
    ref = {"none": (.885, .657, .348, .455), "class_weight_balanced": (.791, .373, .758, .500),
           "smote": (.793, .374, .742, .498)}
    for k, vals in ref.items():
        got = (i.loc[k, "accuracy"], i.loc[k, "precision"], i.loc[k, "recall"], i.loc[k, "f1"])
        show(f"imbalance {k}", all(near(a, b, .02) for a, b in zip(got, vals)))
    show("balanced recall > none recall + 0.25 and none accuracy higher",
         i.loc["class_weight_balanced", "recall"] > i.loc["none", "recall"] + .25
         and i.loc["none", "accuracy"] > i.loc["class_weight_balanced", "accuracy"])


def part_d_threshold():
    t = pd.read_csv(O / "threshold_table.csv")
    show("threshold_table 13 rows", len(t) == 13)
    r = t[t["threshold"].round(2) == 0.30].iloc[0]
    show("0.30: tp 37, fp 33, fn 29 (+-1), net 27160 (+-1500)",
         near(r["tp"], 37, 1) and near(r["fp"], 33, 1) and near(r["fn"], 29, 1) and near(r["net_value_inr"], 27160, 1500))
    show("net_value formula in every row",
         all(abs(x.tp * 0.35 * 4800 - (x.tp + x.fp) * 500 - x.net_value_inr) < 0.05 for x in t.itertuples()))
    c = json.loads((O / "chosen_threshold.json").read_text())
    show("threshold 0.25-0.35", 0.25 <= c["threshold"] <= 0.35)
    show("net value near 27160", near(c["net_value_inr"], 27160, 1500))
    show("f1 optimal threshold 0.25 or 0.30", round(c["f1_optimal_threshold"], 2) in (0.25, 0.30))
    show("net at f1 optimal near 26700", near(c["net_value_at_f1_optimal_inr"], 26700, 1500))
    co = pd.read_csv(O / "lr_coefficients.csv").set_index("feature")["coefficient"]
    show("lr_coefficients 12 rows", len(co) == 12)
    neg = ["tenure_months", "autopay", "usage_change_pct", "contract_one-year", "contract_two-year"]
    pos = ["monthly_charges_inr", "support_calls_30d", "tickets_90d"]
    show("coefficient signs", all(co[f] < 0 for f in neg) and all(co[f] > 0 for f in pos))
    sc = pd.read_csv(O / "churn_scores.csv")
    show("churn_scores 2388 rows", len(sc) == 2388)
    s = json.loads((O / "churn_scores_summary.json").read_text())
    show("oof_roc_auc 0.85-0.89", 0.85 <= s["oof_roc_auc"] <= 0.89)
    if abs(s["threshold"] - 0.30) < 1e-9:
        rb = s["rows_per_band"]
        show("bands High 352 / Medium 260 / Low 1776 (+-15)",
             near(rb["High"], 352, 15) and near(rb["Medium"], 260, 15) and near(rb["Low"], 1776, 15))
    show("churn rate High >= 0.50 and Low <= 0.08",
         s["churn_rate_per_band"]["High"] >= 0.50 and s["churn_rate_per_band"]["Low"] <= 0.08)


section("Part C")
for f in (part_c_describe, part_c_sampling, part_c_tests):
    safe(f)
section("Part D")
for f in (part_d_basic, part_d_models, part_d_threshold):
    safe(f)