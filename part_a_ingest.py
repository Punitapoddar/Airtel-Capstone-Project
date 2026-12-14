
import os
import json
import time
import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": "Bearer " + token}

    rows = []
    stats = {
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0
    }

    page = 1

    while True:
        failures = 0

        while True:
            stats["api_calls"] += 1

            try:
                response = api.get(
                    page=page,
                    per_page=per_page,
                    headers=headers
                )

            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                failures += 1

                if failures >= 5:
                    raise RuntimeError("Too many timeouts")

                wait = 2 ** (failures - 1)
                stats["simulated_wait_seconds"] += wait
                sleep(wait)
                continue

            status = response.status_code

            if status == 429:
                stats["rate_limited_429"] += 1
                failures += 1

                if failures >= 5:
                    raise RuntimeError("Too many rate limits")

                retry_after = response.headers.get("Retry-After")

                if retry_after is not None:
                    wait = float(retry_after)
                else:
                    wait = 2 ** (failures - 1)

                stats["simulated_wait_seconds"] += wait
                sleep(wait)
                continue

            if status in (400, 401):
                raise RuntimeError("API error: " + str(status))

            if status != 200:
                raise RuntimeError("Unexpected status: " + str(status))

            data = response.json()
            break

        if not data:
            break

        rows.extend(data)
        stats["pages_with_data"] += 1
        page += 1

    raw_count = len(rows)

    unique_rows = []
    seen = set()

    for row in rows:
        ticket_id = row["ticket_id"]

        if ticket_id not in seen:
            seen.add(ticket_id)
            unique_rows.append(row)

    stats["raw_rows_fetched"] = raw_count
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = raw_count - len(unique_rows)

    return unique_rows, stats


def main():
    os.makedirs("outputs", exist_ok=True)

    api = MockTicketAPI()

    tickets, stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda s: None
    )

    auth_api = MockTicketAPI()
    auth_response = auth_api.get(
        page=1,
        per_page=50,
        headers={}
    )

    stats["auth_failure_status"] = auth_response.status_code
    stats["auth_failure_retried"] = False

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=4)

    print(stats)


if __name__ == "__main__":
    main()

