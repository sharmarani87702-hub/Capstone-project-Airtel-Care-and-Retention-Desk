"""Task 4 - schema validation (no normalisation)."""
from collections import Counter
from pathlib import Path

import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_TOKENS = {"", "NA", "null", "None"}
RAW_SUBS = Path("data/raw_subscribers.csv")        # ASSUMPTION: file name
CLEAN_SUBS = Path("data/clean/subscribers.csv")


def is_missing(v):
    return v is None or (isinstance(v, float) and v != v) or str(v).strip() in MISSING_TOKENS


def safe_int(v):
    try:
        return int(str(v).strip())
    except (ValueError, TypeError):
        return None


def safe_float(v):
    try:
        f = float(str(v).strip())
        return None if f != f else f
    except (ValueError, TypeError):
        return None


def validate_record(record, schema):
    """Return list of (field, rule). Order: required -> type -> min -> max -> allowed."""
    out = []
    for field, rule in schema.items():
        v = record.get(field)
        if is_missing(v):
            if rule.get("required"):
                out.append((field, "required"))
            continue
        num = None
        if rule["type"] in ("int", "float"):
            num = safe_int(v) if rule["type"] == "int" else safe_float(v)
            if num is None:
                out.append((field, "type"))
                continue
        if "min" in rule and num is not None and num < rule["min"]:
            out.append((field, "min"))
        if "max" in rule and num is not None and num > rule["max"]:
            out.append((field, "max"))
        if "allowed" in rule and v not in rule["allowed"]:   # exact string, "One-Year" is a violation
            out.append((field, "allowed"))
    return out


def run_stage(stage, path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    counts, bad_rows = Counter(), 0
    for rec in df.to_dict("records"):
        v = validate_record(rec, SCHEMA)
        bad_rows += bool(v)
        counts.update(v)
    rows = [(stage, f, r, counts[(f, r)])
            for f in SCHEMA for r in ("required", "type", "min", "max", "allowed")
            if counts[(f, r)]]
    rows.append((stage, "ALL", "rows_with_any_violation", bad_rows))
    return rows


def main():
    rows = run_stage("raw", RAW_SUBS) + run_stage("clean", CLEAN_SUBS)
    Path("outputs").mkdir(exist_ok=True)
    pd.DataFrame(rows, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False)


if __name__ == "__main__":
    main()