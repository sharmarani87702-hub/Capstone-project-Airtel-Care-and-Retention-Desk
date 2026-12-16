# NOTE on rounding: SQLite's ROUND rounds an exact half away from zero, while pandas rounds an exact half
# to the even digit. On such a value the two engines can differ by exactly 0.01 (S1861 in q08: SQLite -15.63,
# pandas -15.62). The comparison below therefore allows abs(a - b) <= 0.01 + 1e-9, which also absorbs the
# floating-point error (abs(-15.63 - -15.62) is 0.010000000000001563).
"""Task 4 - recompute q02, q03, q05, q07, q08 in pandas (and q07 in DuckDB) and compare with SQLite."""
import csv
import re
import sqlite3
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from run_queries import load_queries

DB = "data/care.db"
OUT = Path("outputs")
TOL = 0.01 + 1e-9


def sqlite_df(con, sql):
    cur = con.execute(sql)
    return pd.DataFrame(cur.fetchall(), columns=[d[0] for d in cur.description])


def frames_match(a, b):
    if len(a) != len(b) or list(a.columns) != list(b.columns):
        return False
    for c in a.columns:
        x, y = a[c].reset_index(drop=True), b[c].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if not np.all(np.isclose(x.astype(float).to_numpy(), y.astype(float).to_numpy(),
                                     atol=TOL, rtol=0, equal_nan=True)):
                return False
        elif not (x.fillna("").astype(str) == y.fillna("").astype(str)).all():
            return False
    return True


# ---------------------------------------------------------------- pandas versions
def pd_q02(subs, plans, tk, usage):
    m = subs.merge(plans[["plan_id"]], on="plan_id", how="inner")
    g = m.groupby("plan_id").agg(subscribers=("subscriber_id", "count"),
                                 avg_charges_inr=("monthly_charges_inr", "mean"),
                                 n_churned=("churned", "sum")).reset_index()
    g["churn_rate_pct"] = 100.0 * g["n_churned"] / g["subscribers"]
    return g[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].round(2)


def pd_q03(subs, plans, tk, usage):
    n = subs.groupby("plan_id").size().rename("subscribers").reset_index()
    m = plans[["plan_id", "plan_name"]].merge(n, on="plan_id", how="left")
    m["subscribers"] = m["subscribers"].fillna(0).astype(int)
    return m.sort_values("plan_id").reset_index(drop=True)


def pd_q05(subs, plans, tk, usage):
    b = set(tk.loc[tk["category"] == "billing", "subscriber_id"])
    r = set(tk.loc[tk["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(b) + len(r), "n_union": len(b | r),
                          "n_intersect": len(b & r), "n_billing_only": len(b - r)}])


def pd_q07(subs, plans, tk, usage):
    d = subs[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    d = d.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    g = d.groupby("city")["monthly_charges_inr"]
    d["row_num"] = d.groupby("city").cumcount() + 1
    d["rnk"] = g.rank(method="min", ascending=False).astype(int)
    d["dense_rnk"] = g.rank(method="dense", ascending=False).astype(int)
    d["city_avg_charges_inr"] = g.transform("mean").round(2)
    return d[d["row_num"] <= 3].sort_values(["city", "row_num"]).reset_index(drop=True)


def pd_q08(subs, plans, tk, usage):
    u = usage.sort_values(["subscriber_id", "month"]).copy()
    u["prev"] = u.groupby("subscriber_id")["data_gb"].shift(1)
    u["avg3"] = (u.groupby("subscriber_id")["data_gb"].rolling(3, min_periods=1).mean()
                 .reset_index(level=0, drop=True))
    o = u[u["month"] == "2026-10"]
    return pd.DataFrame({
        "subscriber_id": o["subscriber_id"].values,
        "usage_oct_gb": o["data_gb"].values,
        "usage_sep_gb": o["prev"].values,
        "usage_change_pct": ((o["data_gb"] - o["prev"]) / o["prev"] * 100).round(2).values,
        "usage_3m_avg_gb": o["avg3"].round(2).values,
    }).sort_values("subscriber_id").reset_index(drop=True)


PANDAS = {"q02_plan_summary": pd_q02, "q03_plan_leftjoin": pd_q03, "q05_set_operations": pd_q05,
          "q07_top_per_city": pd_q07, "q08_usage_trend": pd_q08}


# ---------------------------------------------------------------- DuckDB version
def duck_run(sql, subscribers, monthly_usage):
    """Runs the same SQL text in DuckDB on the two DataFrames (referenced by their variable names)."""
    return duckdb.sql(sql).df()


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def main():
    OUT.mkdir(exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")
    subs = pd.read_sql_query("SELECT * FROM subscribers", con)
    plans = pd.read_sql_query("SELECT * FROM plans", con)
    tk = pd.read_sql_query("SELECT * FROM tickets", con)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)
    Q = load_queries()

    recon, seconds = [], []
    for name, fn in PANDAS.items():
        sql_df = sqlite_df(con, Q[name])
        other = fn(subs, plans, tk, usage)
        recon.append((name.split("_")[0], "pandas", len(sql_df), len(other), str(frames_match(sql_df, other)).lower()))

    sql7 = sqlite_df(con, Q["q07_top_per_city"])
    duck7 = duck_run(Q["q07_top_per_city"], subs, usage)
    recon.append(("q07", "duckdb", len(sql7), len(duck7), str(frames_match(sql7, duck7)).lower()))

    # the first column holds q02 / q03 / ... (short query name)
    with open(OUT / "sql_pandas_reconciliation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query", "engine", "rows_sql", "rows_other", "match"])
        w.writerows(recon)

    # q01 without LIMIT / OFFSET
    unpaged = re.sub(r"\s*LIMIT\s+\d+\s+OFFSET\s+\d+\s*;?", "", Q["q01_filter"], flags=re.I)
    n = len(con.execute(unpaged).fetchall())
    (OUT / "q01_unpaged_rows.txt").write_text(f"{n}\n")

    # timings for q07 and q08
    for q, py in (("q07", pd_q07), ("q08", pd_q08)):
        full = "q07_top_per_city" if q == "q07" else "q08_usage_trend"
        _, s_sql = timed(lambda: con.execute(Q[full]).fetchall())
        _, s_pd = timed(lambda: py(subs, plans, tk, usage))
        _, s_dk = timed(lambda: duck_run(Q[full], subs, usage))
        seconds += [("sqlite", q, round(s_sql, 4)), ("pandas", q, round(s_pd, 4)), ("duckdb", q, round(s_dk, 4))]
    with open(OUT / "engine_comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["engine", "query", "seconds"])
        w.writerows(seconds)

    print(pd.DataFrame(recon, columns=["query", "engine", "rows_sql", "rows_other", "match"]))
    print("q01 unpaged rows:", n)
    print(pd.DataFrame(seconds, columns=["engine", "query", "seconds"]))


if __name__ == "__main__":
    main() 