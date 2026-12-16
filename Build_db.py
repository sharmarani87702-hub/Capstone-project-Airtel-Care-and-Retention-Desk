"""Task 1 and 2 - build data/care.db from the clean files and prove the constraints work."""
import csv
import sqlite3
from pathlib import Path

import pandas as pd

DB = Path("data/care.db")
CLEAN = Path("data/clean")
OUT = Path("outputs")
TABLES = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")          # every connection enforces foreign keys
    return con


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def none_if_empty(v):
    return None if v == "" else v


def load(con):
    plans = read("data/plans.csv")
    con.executemany("INSERT INTO plans VALUES (?,?,?,?,?)",
                    [(r.plan_id, r.plan_name, r.line, int(r.monthly_price_inr), int(r.data_cap_gb))
                     for r in plans.itertuples()])

    agents = read("data/agents.csv")
    con.executemany("INSERT INTO agents VALUES (?,?,?,?,?)",
                    [(r.agent_id, r.agent_name, r.city, float(r.hours_before), float(r.hours_after))
                     for r in agents.itertuples()])

    subs = read(CLEAN / "subscribers.csv")
    con.executemany(
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
        "monthly_charges_inr, support_calls_30d, autopay, signup_date, cancellation_reason, "
        "retention_offer_declined, churned) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [(r.subscriber_id, r.name, r.phone, r.city, r.plan_id, r.contract, int(r.tenure_months),
          float(r.monthly_charges_inr), int(r.support_calls_30d), 1 if r.autopay == "Yes" else 0,
          none_if_empty(r.signup_date), none_if_empty(r.cancellation_reason),
          int(r.retention_offer_declined), int(r.churned))
         for r in subs.itertuples()])

    tk = read(CLEAN / "tickets.csv")
    con.executemany(
        "INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?,?,?)",
        [(r.ticket_id, r.subscriber_id, r.created_at, r.category, r.channel, r.priority, r.city,
          r.agent_id, None if r.resolution_hours == "" else float(r.resolution_hours), r.text)
         for r in tk.itertuples()])

    us = read(CLEAN / "monthly_usage.csv")
    con.executemany("INSERT INTO monthly_usage VALUES (?,?,?)",
                    [(r.subscriber_id, r.month, float(r.data_gb)) for r in us.itertuples()])
    con.commit()


def counts(con):
    return [(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in TABLES]


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


GOOD = dict(subscriber_id="S9001", name="Test User", phone="1000000001", city="Delhi", plan_id="P01",
            contract="month-to-month", tenure_months=12, monthly_charges_inr=500.0,
            support_calls_30d=2, autopay=1, signup_date="2026-01-01", cancellation_reason=None,
            retention_offer_declined=0, churned=0)


def insert_subscriber(con, **over):
    row = dict(GOOD, **over)
    cols = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    con.execute(f"INSERT INTO subscribers ({cols}) VALUES ({marks})", list(row.values()))


def run_tests(con):
    existing_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
    any_agent = con.execute("SELECT agent_id FROM agents LIMIT 1").fetchone()[0]
    tests = [
        ("fk_unknown_plan", lambda: insert_subscriber(con, plan_id="P99")),
        ("pk_duplicate", lambda: insert_subscriber(con, subscriber_id="S0001")),
        ("unique_phone", lambda: insert_subscriber(con, phone=existing_phone)),
        ("not_null_name", lambda: insert_subscriber(con, name=None)),
        ("fk_unknown_subscriber", lambda: con.execute(
            "INSERT INTO tickets VALUES ('T99999','S9999','2026-08-01 10:00:00','billing','app',"
            "'Low','Delhi',?,NULL,'test')", (any_agent,))),
    ]
    rows = []
    for name, action in tests:
        try:
            action()
            rows.append((name, "false", ""))
        except sqlite3.IntegrityError as e:
            rows.append((name, "true", str(e)))
        finally:
            con.rollback()

    # sixth row: defaults
    try:
        con.execute(
            "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
            "monthly_charges_inr, autopay, retention_offer_declined, churned) "
            "VALUES ('S9002','Default Test','1000000002','Delhi','P01','month-to-month',12,500.0,1,0,0)")
        country, calls = con.execute(
            "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id='S9002'").fetchone()
        rows.append(("defaults", "false", f"country={country};support_calls_30d={calls}"))
    finally:
        con.rollback()
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    if DB.exists():
        DB.unlink()
    con = connect()
    con.executescript(Path("schema.sql").read_text(encoding="utf-8"))
    con.execute("PRAGMA foreign_keys = ON")
    load(con)
    before = counts(con)

    tests = run_tests(con)
    write_csv(OUT / "constraint_tests.csv", ["test", "raised", "message"], tests)

    after = counts(con)
    assert before == after, "a test insert was not rolled back"
    write_csv(OUT / "db_counts.csv", ["table", "rows"], after)
    print(after)
    for t in tests:
        print(t)
    con.close()


if __name__ == "__main__":
    main()