"""Task 3 - run the nine named queries in queries.sql and write their results."""
import csv
import re
import sqlite3
from pathlib import Path

DB = "data/care.db"
OUT = Path("outputs")


def load_queries(path="queries.sql"):
    queries, name, buf = {}, None, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"--\s*name:\s*(\S+)", line)
        if m:
            if name:
                queries[name] = "\n".join(buf).strip()
            name, buf = m.group(1), []
        elif name:
            buf.append(line)
    if name:
        queries[name] = "\n".join(buf).strip()
    return queries


def run_all():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")
    results = {}
    for name, sql in load_queries().items():
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description]
        results[name] = (cols, cur.fetchall())
    con.close()
    return results


def write(path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    for name, (cols, rows) in run_all().items():
        write(OUT / f"{name}.csv", cols, rows)
        if name == "q09_features":
            write(OUT / "subscriber_features.csv", cols, rows)
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()