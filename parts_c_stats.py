"""Part C - statistical evidence. Run: python part_c_stats.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path("outputs")
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def r(v, d=2):
    return round(float(v), d)


def p_fmt(p):
    return float(f"{p:.6g}")


def decision(p):
    return "reject_H0" if p < 0.05 else "fail_to_reject_H0"


def main():
    OUT.mkdir(exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv")
    df = tickets[tickets["resolution_hours"].notna()].copy()      # closed tickets (3,492 rows)
    x = df["resolution_hours"]
    values = x.to_numpy()
    n, mean = len(x), x.mean()
    sd_pop = x.std(ddof=0)
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1

    # ---- Task 1: descriptives and outliers
    desc = [("n", n), ("mean", r(mean)), ("median", r(x.median())), ("std_sample", r(x.std(ddof=1))),
            ("std_population", r(sd_pop)), ("skew", r(x.skew())), ("q1", r(q1)), ("q3", r(q3))]
    pd.DataFrame(desc, columns=["metric", "value"]).to_csv(OUT / "descriptives.csv", index=False)

    outl = [("iqr", k, int((x > q3 + k * iqr).sum())) for k in (1.0, 1.5, 3.0)]
    outl.append(("zscore", 3, int((((x - mean) / sd_pop).abs() > 3).sum())))
    pd.DataFrame(outl, columns=["method", "parameter", "count"]).to_csv(OUT / "outliers.csv", index=False)

    # ---- Task 2: sampling and the central limit theorem
    pop_share = df["city"].value_counts(normalize=True)

    def tvd(sample):
        share = sample["city"].value_counts(normalize=True).reindex(pop_share.index, fill_value=0)
        return 0.5 * (share - pop_share).abs().sum()

    samples = {
        "srs": df.sample(400, random_state=7),
        "stratified": df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7),
        "convenience": df.sort_values(["city", "ticket_id"]).head(400),
    }
    rows = [(name, len(s), r(abs(s["resolution_hours"].mean() - mean), 3), r(tvd(s), 3))
            for name, s in samples.items()]
    pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"]).to_csv(OUT / "sampling.csv", index=False)

    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    se = sd_pop / np.sqrt(50)
    emp = means.std(ddof=1)
    clt = {"empirical_sd_of_means": r(emp, 4), "theoretical_se": r(se, 4), "ratio": r(emp / se, 4),
           "skew_of_means": r(pd.Series(means).skew(), 4), "skew_of_population": r(x.skew(), 4)}
    (OUT / "clt.json").write_text(json.dumps(clt, indent=2))

    # ---- Task 3: five hypothesis tests
    tests = []
    s = x.std(ddof=1)

    t1 = (mean - 24) / (s / np.sqrt(n))
    p1 = float(2 * stats.t.sf(abs(t1), n - 1))
    tests.append(("T1", "One-sample t: mean resolution time = 24 h (closed tickets)", r(t1, 4), n - 1, p_fmt(p1), decision(p1)))

    created = pd.to_datetime(df["created_at"])
    weekend = (created.dt.dayofweek >= 5).to_numpy()
    a, b = values[~weekend], values[weekend]
    t2 = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    df2 = len(a) + len(b) - 2
    p2 = float(2 * stats.t.sf(abs(t2), df2))
    tests.append(("T2", "Two-sample t: weekday vs weekend mean resolution time", r(t2, 4), df2, p_fmt(p2), decision(p2)))

    agents = pd.read_csv("data/agents.csv")
    d = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    p3 = float(2 * stats.t.sf(abs(t3), len(d) - 1))
    tests.append(("T3", "Paired t: agent hours_before - hours_after = 0", r(t3, 4), len(d) - 1, p_fmt(p3), decision(p3)))

    metro = df[df["city"].isin(METROS)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"].to_numpy() for c in METROS]
    f, p4 = stats.f_oneway(*groups)
    tests.append(("T4", "One-way ANOVA: equal mean resolution time in four metro cities", r(f, 4), len(METROS) - 1,
                  p_fmt(p4), decision(p4)))

    table = pd.crosstab(metro["city"], metro["channel"])
    chi2, p5, dof, _ = stats.chi2_contingency(table)
    tests.append(("T5", "Chi-square: channel mix independent of city (four metros)", r(chi2, 4), int(dof),
                  p_fmt(p5), decision(p5)))
    pd.DataFrame(tests, columns=["test_id", "description", "statistic", "df", "p_value", "decision"]).to_csv(
        OUT / "hypothesis_tests.csv", index=False)

    # ---- Task 4: confidence intervals and error rates
    ci = []
    for c, g in zip(METROS, groups):
        m, sd, k = g.mean(), g.std(ddof=1), len(g)
        half = stats.t.ppf(0.975, k - 1) * sd / np.sqrt(k)
        ci.append((c, k, r(m), r(m - half), r(m + half)))
    pd.DataFrame(ci, columns=["city", "n", "mean", "ci_low", "ci_high"]).to_csv(
        OUT / "confidence_intervals.csv", index=False)

    err = []
    for true_mean, size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        pop = values - values.mean() + true_mean
        rng = np.random.default_rng(11)                       # fresh generator for every scenario
        crit = stats.t.ppf(0.975, size - 1)
        rejected = 0
        for _ in range(2000):
            sample = rng.choice(pop, size=size, replace=True)
            t = (sample.mean() - 24) / (sample.std(ddof=1) / np.sqrt(size))
            rejected += abs(t) > crit
        err.append((true_mean, size, rejected / 2000))
    pd.DataFrame(err, columns=["true_mean", "sample_size", "rejection_rate"]).to_csv(
        OUT / "error_rates.csv", index=False)
    print("Part C done")


if __name__ == "__main__":
    main()