
import csv
import sqlite3
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"
DB_PATH = BASE_DIR / "data" / "care.db"
SCHEMA_PATH = BASE_DIR / "schema.sql"


def read_csv(filename):
    if filename in ("plans.csv", "agents.csv"):
        path = BASE_DIR / "data" / filename
    else:
        path = DATA_DIR / filename

    with open(path, "r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def to_int(value):
    if value is None or value == "":
        return None

    value = str(value).strip().lower()

    if value in ("yes", "true"):
        return 1
    if value in ("no", "false"):
        return 0

    return int(float(value))


def to_float(value):
    if value is None or value == "":
        return None
    return float(value)


def clean_optional(value):
    if value is None or str(value).strip() == "":
        return None
    return value


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)

    # Start with a fresh database
    if DB_PATH.exists():
        DB_PATH.unlink()

    connection = sqlite3.connect(DB_PATH)
    connection.execute("PRAGMA foreign_keys = ON")

    try:
        # Create all five tables
        with open(SCHEMA_PATH, "r", encoding="utf-8") as file:
            connection.executescript(file.read())

        # Load plans
        plans = read_csv("plans.csv")
        connection.executemany(
            """
            INSERT INTO plans
            (plan_id, plan_name, line, monthly_price_inr, data_cap_gb)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    r["plan_id"],
                    r["plan_name"],
                    r["line"],
                    to_float(r["monthly_price_inr"]),
                    to_float(r["data_cap_gb"]),
                )
                for r in plans
            ],
        )

       
        # Load subscribers
        subscribers = read_csv("subscribers.csv")

        connection.executemany(
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d,
                autopay, signup_date, churned, cancellation_reason,
                retention_offer_declined
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r["subscriber_id"],
                    r["name"],
                    r["phone"],
                    r["city"],
                    r["plan_id"],
                    r["contract"],
                    to_int(r["tenure_months"]),
                    to_float(r["monthly_charges_inr"]),
                    to_int(r["support_calls_30d"]),
                    to_int(r["autopay"]),
                    clean_optional(r["signup_date"]),
                    to_int(r["churned"]),
                    clean_optional(r["cancellation_reason"]),
                    to_int(r["retention_offer_declined"]),
                )
                for r in subscribers
            ],
        )

        
        # Load agents
        agents = read_csv("agents.csv")
        connection.executemany(
            """
            INSERT INTO agents
            (agent_id, agent_name, city, hours_before, hours_after)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    r["agent_id"],
                    r["agent_name"],
                    r["city"],
                    to_int(r["hours_before"]),
                    to_int(r["hours_after"]),
                )
                for r in agents
            ],
        )


        # Load tickets
        tickets = read_csv("tickets.csv")
        connection.executemany(
            """
            INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category,
                channel, priority, city, agent_id, resolution_hours
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r["ticket_id"],
                    r["subscriber_id"],
                    r["created_at"],
                    r["category"],
                    r["channel"],
                    r["priority"],
                    r["city"],
                    r["agent_id"],
                    to_float(r["resolution_hours"]),
                )
                for r in tickets
            ],
        )

        # Load monthly usage
        usage = read_csv("monthly_usage.csv")
        connection.executemany(
            """
            INSERT INTO monthly_usage
            (subscriber_id, month, usage_gb)
            VALUES (?, ?, ?)
            """,
            [
                (
                    r["subscriber_id"],
                    r["month"],
                    to_float(r["data_gb"]),
                )
                for r in usage
            ],
        )

        connection.commit()

        # Constraint tests
        constraint_results = []

        def test_constraint(test_name, sql, values):
            try:
                connection.execute("SAVEPOINT constraint_test")
                connection.execute(sql, values)
                connection.execute("ROLLBACK TO constraint_test")
                connection.execute("RELEASE constraint_test")

                constraint_results.append({
                    "test": test_name,
                    "raised": False,
                    "message": "No error raised",
                })

            except sqlite3.IntegrityError as error:
                connection.execute("ROLLBACK TO constraint_test")
                connection.execute("RELEASE constraint_test")

                constraint_results.append({
                    "test": test_name,
                    "raised": True,
                    "message": str(error),
                })

        # Get existing subscriber details
        existing = connection.execute(
            "SELECT subscriber_id, phone, city, plan_id FROM subscribers LIMIT 1"
        ).fetchone()

        sid, phone, city, plan_id = existing

        # 1. Foreign key: unknown plan
        test_constraint(
            "fk_unknown_plan",
            """
            INSERT INTO subscribers
            (subscriber_id, name, phone, city, plan_id, contract,
             tenure_months, monthly_charges_inr, autopay, churned,
             retention_offer_declined)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("TEST1", "Test User", "9999999991", city, "P99",
             "one-year", 12, 500, 1, 0, 0),
        )

        # 2. Duplicate primary key
        test_constraint(
            "pk_duplicate",
            """
            INSERT INTO subscribers
            (subscriber_id, name, phone, city, plan_id, contract,
             tenure_months, monthly_charges_inr, autopay, churned,
             retention_offer_declined)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (sid, "Test User", "9999999992", city, plan_id,
             "one-year", 12, 500, 1, 0, 0),
        )

        # 3. Duplicate unique phone
        test_constraint(
            "unique_phone",
            """
            INSERT INTO subscribers
            (subscriber_id, name, phone, city, plan_id, contract,
             tenure_months, monthly_charges_inr, autopay, churned,
             retention_offer_declined)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("TEST3", "Test User", phone, city, plan_id,
             "one-year", 12, 500, 1, 0, 0),
        )

        # 4. NOT NULL name
        test_constraint(
            "not_null_name",
            """
            INSERT INTO subscribers
            (subscriber_id, name, phone, city, plan_id, contract,
             tenure_months, monthly_charges_inr, autopay, churned,
             retention_offer_declined)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("TEST4", None, "9999999994", city, plan_id,
             "one-year", 12, 500, 1, 0, 0),
        )

        # 5. Foreign key: unknown subscriber in ticket
        agent_id = connection.execute(
            "SELECT agent_id FROM agents LIMIT 1"
        ).fetchone()[0]

        test_constraint(
            "fk_unknown_subscriber",
            """
            INSERT INTO tickets
            (ticket_id, subscriber_id, created_at, category, channel,
             priority, city, agent_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("TEST5", "S9999", "2026-01-01", "billing", "phone",
             "low", city, agent_id),
        )

        # 6. Test default values
        connection.execute("SAVEPOINT default_test")

        connection.execute(
            """
            INSERT INTO subscribers
            (subscriber_id, name, phone, city, plan_id, contract,
             tenure_months, monthly_charges_inr, autopay, churned,
             retention_offer_declined)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("TEST6", "Default Test", "9999999996", city, plan_id,
             "one-year", 12, 500, 1, 0, 0),
        )

        defaults = connection.execute(
            """
            SELECT country, support_calls_30d
            FROM subscribers WHERE subscriber_id = 'TEST6'
            """
        ).fetchone()

        connection.execute("ROLLBACK TO default_test")
        connection.execute("RELEASE default_test")

        constraint_results.append({
            "test": "defaults",
            "raised": False,
            "message": f"country={defaults[0]};support_calls_30d={defaults[1]}",
        })

        # Save constraint test results
        with open(
            OUTPUT_DIR / "constraint_tests.csv",
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=["test", "raised", "message"]
            )
            writer.writeheader()
            writer.writerows(constraint_results)

        # Count rows in every table
        table_names = [
            "plans",
            "subscribers",
            "agents",
            "tickets",
            "monthly_usage",
        ]

        counts = []
        for table in table_names:
            count = connection.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            counts.append({"table": table, "rows": count})

        # Save database counts
        with open(
            OUTPUT_DIR / "db_counts.csv",
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=["table", "rows"]
            )
            writer.writeheader()
            writer.writerows(counts)

        print("Database created successfully!")
        for item in counts:
            print(item["table"], item["rows"])

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


if __name__ == "__main__":
    main()
