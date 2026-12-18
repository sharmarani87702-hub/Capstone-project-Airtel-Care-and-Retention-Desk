"""Part D - churn model, leakage check and outreach threshold. Run: python part_d_model.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

OUT = Path("outputs")
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]


def lr_pipeline(**kw):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000, random_state=42, **kw))


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv("outputs/subscriber_features.csv")            # file order, no sorting
    for c in ("tickets_90d", "high_priority_tickets"):
        df[c] = df[c].fillna(0)                                     # empty count = no ticket

    X = pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, drop_first=True).astype(float)
    y = df["churned"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    skf = StratifiedKFold(5, shuffle=True, random_state=42)

    # ---- Task 1: split and baseline
    base = {"train_rows": len(X_train), "test_rows": len(X_test),
            "train_churners": int(y_train.sum()), "test_churners": int(y_test.sum()),
            "lazy_accuracy": round(float((y_test == 0).mean()), 4), "lazy_recall": 0}

    # ---- Task 2: leakage hunt
    scan_frame = df[NUMERIC].copy()
    scan_frame["avg_resolution_hours"] = scan_frame["avg_resolution_hours"].fillna(
        scan_frame["avg_resolution_hours"].median())
    scan_frame["retention_offer_declined"] = df["retention_offer_declined"]
    scan_frame["cancellation_reason"] = df["cancellation_reason"].notna().astype(int)
    scan = []
    for c in scan_frame.columns:
        a = roc_auc_score(y, scan_frame[c])
        single = max(a, 1 - a)
        scan.append((c, round(single, 3), bool(single >= 0.90)))
    pd.DataFrame(scan, columns=["feature", "single_feature_auc", "flagged"]).to_csv(
        OUT / "leakage_scan.csv", index=False)

    X_leak = X.copy()
    X_leak["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
    X_leak["cancellation_reason"] = scan_frame["cancellation_reason"].astype(float)
    comp = []
    for name, frame in (("clean", X), ("with_leaks", X_leak)):
        pipe = lr_pipeline().fit(frame.loc[X_train.index], y_train)
        auc = roc_auc_score(y_test, pipe.predict_proba(frame.loc[X_test.index])[:, 1])
        coef = np.abs(pipe[-1].coef_[0])
        big = int(np.argmax(coef))
        others = np.delete(coef, big)
        comp.append((name, round(auc, 4), round(float(coef[big]), 4), round(float(np.median(others)), 4)))
    pd.DataFrame(comp, columns=["variant", "test_auc", "largest_abs_coefficient",
                                "median_abs_other_coefficients"]).to_csv(
        OUT / "leakage_model_comparison.csv", index=False)

    # ---- Task 3: compare model families (clean features only)
    models = {"lr": LogisticRegression(max_iter=1000, random_state=42)}
    for k in (3, 5, 7, 9, 11):
        models[f"knn_k{k}"] = KNeighborsClassifier(n_neighbors=k)
    models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=42)
    models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=42)
    models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)
    for n in (10, 20, 50, 100):
        models[f"rf_{n}"] = RandomForestClassifier(n_estimators=n, random_state=42)
    for lr in (0.1, 0.5):
        models[f"gb_lr{lr}"] = GradientBoostingClassifier(learning_rate=lr, max_depth=3, n_estimators=100,
                                                          random_state=42)
    rows = []
    for name, model in models.items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
        cv = cross_validate(pipe, X_train, y_train, cv=skf, return_train_score=True,
                            scoring={"f1": "f1", "auc": "roc_auc", "acc": "accuracy"})
        auc_m, auc_s = cv["test_auc"].mean(), cv["test_auc"].std(ddof=1)
        rows.append((name, cv["test_f1"].mean(), cv["test_f1"].std(ddof=1), auc_m, auc_s,
                     auc_m - 2 * auc_s, auc_m + 2 * auc_s, cv["test_acc"].mean(), cv["train_acc"].mean(),
                     cv["fit_time"].mean()))
    pd.DataFrame(rows, columns=["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std", "cv_auc_low",
                                "cv_auc_high", "cv_accuracy_mean", "train_accuracy_mean",
                                "fit_seconds_mean"]).round(4).to_csv(OUT / "model_comparison.csv", index=False)

    # ---- Task 4: three ways to handle the imbalance
    imputer = SimpleImputer(strategy="median").fit(X_train)
    scaler = StandardScaler().fit(imputer.transform(X_train))
    Xtr = scaler.transform(imputer.transform(X_train))
    Xte = scaler.transform(imputer.transform(X_test))
    Xsm, ysm = SMOTE(random_state=42).fit_resample(Xtr, y_train)         # training rows only
    base["smote_train_rows"] = int(len(ysm))
    base["smote_train_churners"] = int(ysm.sum())
    (OUT / "split_and_baseline.json").write_text(json.dumps(base, indent=2))

    strategies = {
        "none": LogisticRegression(max_iter=1000, random_state=42).fit(Xtr, y_train),
        "class_weight_balanced": LogisticRegression(max_iter=1000, random_state=42,
                                                    class_weight="balanced").fit(Xtr, y_train),
        "smote": LogisticRegression(max_iter=1000, random_state=42).fit(Xsm, ysm),
    }
    imb = []
    for name, m in strategies.items():
        pred = m.predict(Xte)
        imb.append((name, accuracy_score(y_test, pred), precision_score(y_test, pred, zero_division=0),
                    recall_score(y_test, pred), f1_score(y_test, pred),
                    roc_auc_score(y_test, m.predict_proba(Xte)[:, 1])))
    pd.DataFrame(imb, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]).round(4).to_csv(
        OUT / "imbalance_comparison.csv", index=False)

    # ---- Task 5: choose the threshold by money
    proba = strategies["none"].predict_proba(Xte)[:, 1]
    yt = y_test.to_numpy()

    def table(contact_cost):
        out = []
        for i in range(13):
            t = round(0.10 + 0.05 * i, 2)
            pred = proba >= t
            tp = int((pred & (yt == 1)).sum())
            fp = int((pred & (yt == 0)).sum())
            fn = int((~pred & (yt == 1)).sum())
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            net = tp * 0.35 * 4800 - (tp + fp) * contact_cost
            out.append((t, tp, fp, fn, round(prec, 4), round(rec, 4), round(f1, 4), round(net, 2)))
        return pd.DataFrame(out, columns=["threshold", "tp", "fp", "fn", "precision", "recall", "f1",
                                          "net_value_inr"])

    tt = table(500)
    tt.to_csv(OUT / "threshold_table.csv", index=False)
    best = tt.loc[tt["net_value_inr"].idxmax()]
    best_f1 = tt.loc[tt["f1"].idxmax()]                    # idxmax takes the first (lower) threshold on a tie
    chosen = {"threshold": float(best["threshold"]), "net_value_inr": float(best["net_value_inr"]),
              "f1_optimal_threshold": float(best_f1["threshold"]),
              "net_value_at_f1_optimal_inr": float(best_f1["net_value_inr"])}
    (OUT / "chosen_threshold.json").write_text(json.dumps(chosen, indent=2))
    tt2 = table(1000)
    tt2.to_csv(OUT / "threshold_table_double_cost.csv", index=False)   # extra file for README D-4
    print("double cost best:", tt2.loc[tt2["net_value_inr"].idxmax()].to_dict())

    # ---- Task 6: coefficients and out-of-fold scores
    pipe = lr_pipeline().fit(X_train, y_train)
    pd.DataFrame({"feature": X.columns, "coefficient": pipe[-1].coef_[0]}).round(4).to_csv(
        OUT / "lr_coefficients.csv", index=False)

    oof = cross_val_predict(lr_pipeline(), X, y, cv=skf, method="predict_proba")[:, 1].round(4)
    T = chosen["threshold"]
    band = np.where(oof >= T, "High", np.where(oof >= T / 2, "Medium", "Low"))
    pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": oof, "risk_band": band}).to_csv(
        OUT / "churn_scores.csv", index=False)
    summary = {"oof_roc_auc": round(float(roc_auc_score(y, oof)), 4), "threshold": T,
               "rows_per_band": {b: int((band == b).sum()) for b in ("High", "Medium", "Low")},
               "churn_rate_per_band": {b: round(float(y[band == b].mean()), 4) for b in ("High", "Medium", "Low")}}
    (OUT / "churn_scores_summary.json").write_text(json.dumps(summary, indent=2))
    print("Part D done")


if __name__ == "__main__":
    main()
    