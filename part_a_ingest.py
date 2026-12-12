"""Task 2 - ingest tickets with retry / back-off, de-duplicate, write ingest report."""
import json
import os
import re
import time
from pathlib import Path

import requests

from mock_api import MockTicketAPI


def _get_page(api, page, per_page, headers):
    return api.get(page=page, per_page=per_page, headers=headers)


def fetch_all(api, per_page=50, sleep=time.sleep, send_auth=True):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"} if send_auth else {}
    rows = []
    stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0,
             "timeouts": 0, "simulated_wait_seconds": 0, "waits": []}

    def wait(seconds):
        sleep(seconds)
        stats["simulated_wait_seconds"] += seconds
        stats["waits"].append(seconds)

    page = 1
    while True:
        failures = 0
        while True:
            stats["api_calls"] += 1
            try:
                resp = _get_page(api, page, per_page, headers)
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                failures += 1
                if failures >= 5:
                    raise RuntimeError(f"page {page}: 5 consecutive failures (timeout)")
                wait(2 ** (failures - 1))
                continue

            if resp.status_code == 429:
                stats["rate_limited_429"] += 1
                failures += 1
                if failures >= 5:
                    raise RuntimeError(f"page {page}: 5 consecutive failures (429)")
                ra = (resp.headers or {}).get("Retry-After")
                if ra is not None:
                    sec = float(ra)
                    sec = int(sec) if sec.is_integer() else sec
                else:
                    sec = 2 ** (failures - 1)
                wait(sec)
                continue

            if resp.status_code in (400, 401):
                raise RuntimeError(f"HTTP {resp.status_code} on page {page}")
            if not resp.ok:
                raise RuntimeError(f"HTTP {resp.status_code} on page {page}")
            break

        data = resp.json()
        if not data:
            break
        rows.extend(data)
        stats["pages_with_data"] += 1
        page += 1
    return rows, stats


def dedupe_tickets(rows):
    seen, out = set(), []
    for r in rows:
        if r["ticket_id"] not in seen:
            seen.add(r["ticket_id"])
            out.append(r)
    return out


class _CountingAPI:
    def __init__(self, inner):
        self.inner, self.calls = inner, 0

    def get(self, *a, **k):
        self.calls += 1
        return self.inner.get(*a, **k)


def auth_probe():
    api = _CountingAPI(MockTicketAPI())
    try:
        fetch_all(api, send_auth=False, sleep=lambda s: None)
    except RuntimeError as e:
        m = re.search(r"\b(40[01])\b", str(e))
        return int(m.group(1)) if m else None, api.calls > 1
    return None, False


def main():
    rows, stats = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    unique = dedupe_tickets(rows)
    status, retried = auth_probe()
    report = {
        "raw_rows_fetched": len(rows),
        "unique_tickets": len(unique),
        "duplicates_removed": len(rows) - len(unique),
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": status,
        "auth_failure_retried": retried,
    }
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/ingest_report.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main() 