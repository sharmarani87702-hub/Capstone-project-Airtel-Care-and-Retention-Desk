"""Tasks 3, 5, 6 - audit, clean (repeatable), imputation experiment."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from part_a_ingest import MockTicketAPI, dedupe_tickets, fetch_all

DATA, CLEAN, OUT = Path("data"), Path("data/clean"), Path("outputs")
RAW_SUBS = DATA / "raw_subscribers.csv"             # ASSUMPTION: file names
PLANS = DATA / "plans.csv"
RAW_USAGE = DATA / "monthly_usage.csv"
MISSING_TOKENS = {"", "NA", "null", "None"}

FINAL_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
              "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date",
              "cancellation_reason", "retention_offer_declined", "churned",
              "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed",
              "billing_mismatch", "signup_date_invalid"]


def read_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def is_missing(s):
    return s.str.strip().isin(MISSING_TOKENS)


def differs(total, expected):
    return ~np.isclose(total, expected, atol=0.01)     # NaN total counts as "differs"


# ---------------------------------------------------------------- Task 3: audit
def audit_subscribers(raw, plan_ids):
    ten = pd.to_numeric(raw["tenure_months"].str.strip(), errors="coerce")
    chg = pd.to_numeric(raw["monthly_charges_inr"].str.strip(), errors="coerce")
    tot = pd.to_numeric(raw["total_billed_inr"].str.strip(), errors="coerce")
    evaluable = ten.between(1, 72) & (chg > 0)
    pid = raw["plan_id"].str.strip()
    dedup = raw.drop_duplicates()
    dates = pd.to_datetime(raw["signup_date"], errors="coerce")
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", int(raw.duplicated().sum())),
        ("key_duplicate_rows_after_exact", int(dedup["subscriber_id"].duplicated().sum())),
        ("missing_tenure_months", int(is_missing(raw["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(is_missing(raw["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(is_missing(raw["support_calls_30d"]).sum())),
        ("missing_plan_id", int(is_missing(raw["plan_id"]).sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", int((ten.notna() & ~ten.between(1, 72)).sum())),
        ("monthly_charges_not_positive", int((chg.notna() & (chg <= 0)).sum())),
        ("billing_total_mismatch", int((evaluable & differs(tot, ten * chg)).sum())),
        ("unparseable_signup_date", int(dates.isna().sum())),
        ("unknown_plan_id", int((~is_missing(raw["plan_id"]) & ~pid.isin(plan_ids)).sum())),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


# ---------------------------------------------------------------- Task 5: cleaning steps
def step_trim(df):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        df[c] = df[c].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def step_missing(df):
    df = df.copy()
    for c in df.columns:
        if c != "cancellation_reason":
            df[c] = df[c].where(~df[c].isin(MISSING_TOKENS), np.nan)
    return df


def step_normalise(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:].replace("", np.nan)
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .replace("mnth-to-month", "month-to-month"))
    df["city"] = df["city"].str.title()
    return df


def step_dedupe(df):
    df = df.copy()
    n0 = len(df)
    df = df.drop_duplicates(keep="first")
    exact = n0 - len(df)
    n1 = len(df)
    df["_pos"] = np.arange(len(df))
    df["_lu"] = pd.to_datetime(df["last_updated"], errors="coerce").fillna(pd.Timestamp.min)
    df = (df.sort_values(["subscriber_id", "_lu", "_pos"])
            .drop_duplicates("subscriber_id", keep="last")      # latest last_updated, tie -> later in file
            .drop(columns=["_pos", "_lu"]))
    return df, exact, n1 - len(df)


def step_reject(df, plan_ids):
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(plan_ids)
    rejected = ([("subscriber", s, "missing_plan_id") for s in df.loc[missing, "subscriber_id"]] +
                [("subscriber", s, "unknown_plan_id") for s in df.loc[unknown, "subscriber_id"]])
    return df[~(missing | unknown)].copy(), rejected


def step_numeric(df):
    df = df.copy()
    for c in ["tenure_months", "support_calls_30d", "monthly_charges_inr"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[~df["tenure_months"].between(1, 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan
    return df


def step_impute(df):
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[c + "_imputed"] = df[c].isna()
    for c in ["tenure_months", "support_calls_30d"]:
        df[c] = df[c].fillna(df[c].median()).astype(int)
    plan_med = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = (df["monthly_charges_inr"].fillna(plan_med)
                                 .fillna(df["monthly_charges_inr"].median()))
    return df


def step_dates(df):
    df = df.copy()
    parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    return df


def step_billing(df):
    df = df.copy()
    total = pd.to_numeric(df["total_billed_inr"], errors="coerce")
    ok = ~(df["tenure_months_imputed"] | df["monthly_charges_inr_imputed"])
    df["billing_mismatch"] = ok & differs(total, df["tenure_months"] * df["monthly_charges_inr"])
    return df                                           # totals are never altered


def to_flag(s):
    m = {"1": 1, "1.0": 1, "yes": 1, "y": 1, "true": 1}
    return s.fillna("").str.lower().map(m).fillna(0).astype(int)


def clean_subscribers(raw, plan_ids):
    df = step_trim(raw)
    df = step_missing(df)
    df = step_normalise(df)
    df, exact, stale = step_dedupe(df)
    df, rejected = step_reject(df, plan_ids)
    df = step_numeric(df)
    df = step_impute(df)
    df = step_dates(df)
    df = step_billing(df)
    df["retention_offer_declined"] = to_flag(df["retention_offer_declined"])
    df["churned"] = to_flag(df["churned"])
    df = df.sort_values("subscriber_id").reset_index(drop=True)[FINAL_COLS]
    counts = {
        "exact_duplicates_dropped": exact,
        "stale_key_duplicates_dropped": stale,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
    }
    return df, rejected, counts


def full_clean_run():
    """One complete, independent run: read -> clean -> write -> hash."""
    plan_ids = set(read_raw(PLANS)["plan_id"].str.strip())
    subs, rejected, counts = clean_subscribers(read_raw(RAW_SUBS), plan_ids)
    CLEAN.mkdir(parents=True, exist_ok=True)
    path = CLEAN / "subscribers.csv"
    subs.to_csv(path, index=False)
    return subs, rejected, counts, hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- Task 6: imputation cost
def imputation_experiment(subs):
    d = subs[~subs["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(7)
    hidden = rng.sample(range(len(d)), 200)
    test, rest = d.loc[hidden], d.drop(index=hidden)
    gmean, gmed = rest["monthly_charges_inr"].mean(), rest["monthly_charges_inr"].median()
    pmed = rest.groupby("plan_id")["monthly_charges_inr"].median()
    pred_plan = test["plan_id"].map(pmed).fillna(gmed)
    y = test["monthly_charges_inr"]
    res = [("global_mean", (y - gmean).abs().mean()),
           ("global_median", (y - gmed).abs().mean()),
           ("plan_median", (y - pred_plan).abs().mean())]
    pd.DataFrame(res, columns=["strategy", "mae_inr"]).round(2).to_csv(
        OUT / "imputation_experiment.csv", index=False)


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(exist_ok=True)
    CLEAN.mkdir(parents=True, exist_ok=True)

    raw = read_raw(RAW_SUBS)
    plan_ids = set(read_raw(PLANS)["plan_id"].str.strip())
    audit_subscribers(raw, plan_ids).to_csv(OUT / "audit_report.csv", index=False)

    subs, rej_subs, counts, h1 = full_clean_run()
    _, _, _, h2 = full_clean_run()                       # second independent run
    ids = set(subs["subscriber_id"])

    # tickets
    rows, _ = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    t = pd.DataFrame(dedupe_tickets(rows))
    keep = t["subscriber_id"].isin(ids)
    rej_tickets = [("ticket", x, "orphan_subscriber") for x in t.loc[~keep, "ticket_id"]]
    t = t[keep].copy()
    t["created_at"] = pd.to_datetime(t["created_at"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
    t = t.sort_values("ticket_id").reset_index(drop=True)
    t.to_csv(CLEAN / "tickets.csv", index=False)         # open tickets keep empty resolution_hours

    # monthly usage
    u = read_raw(RAW_USAGE)                              # ASSUMPTION: has subscriber_id and month columns
    ukeep = u["subscriber_id"].isin(ids)
    rej_usage = [("monthly_usage", f"{s}|{m}", "orphan_subscriber")
                 for s, m in zip(u.loc[~ukeep, "subscriber_id"], u.loc[~ukeep, "month"])]
    u[ukeep].to_csv(CLEAN / "monthly_usage.csv", index=False)

    pd.DataFrame(rej_subs + rej_tickets + rej_usage,
                 columns=["entity", "record_id", "reason"]).to_csv(OUT / "rejected_rows.csv", index=False)

    log = dict(counts)
    log.update({"subscribers_out": len(subs), "tickets_out": len(t), "usage_rows_out": int(ukeep.sum()),
                "rejected_tickets": len(rej_tickets), "rejected_usage_rows": len(rej_usage),
                "sha256_run1": h1, "sha256_run2": h2})
    (OUT / "clean_log.json").write_text(json.dumps(log, indent=2))
    assert h1 == h2, "cleaning is not repeatable"

    imputation_experiment(subs)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()