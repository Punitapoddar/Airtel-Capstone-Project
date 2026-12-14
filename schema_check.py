
import os
import pandas as pd
from collections import Counter


SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},

    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]
    },

    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"]
    },

    "tenure_months": {
        "type": "int",
        "required": True,
        "min": 1,
        "max": 72
    },

    "monthly_charges_inr": {
        "type": "float",
        "required": True,
        "min": 1,
        "max": 3000
    },

    "support_calls_30d": {
        "type": "int",
        "required": True,
        "min": 0,
        "max": 20
    },

    "autopay": {
        "type": "str",
        "required": True,
        "allowed": ["Yes", "No"]
    }
}


def is_missing(value):
    value = str(value).strip()
    return value == "" or value in ["NA", "null", "None"]


def safe_int(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def validate_record(record, schema):
    errors = []

    for field, rules in schema.items():

        value = str(record.get(field, "")).strip()

        # Required check
        if is_missing(value):
            if rules.get("required"):
                errors.append((field, "required"))
            continue

        # Type check
        data_type = rules.get("type")

        if data_type == "int":
            converted = safe_int(value)

            if converted is None:
                errors.append((field, "type"))
                continue

        elif data_type == "float":
            converted = safe_float(value)

            if converted is None:
                errors.append((field, "type"))
                continue

        else:
            converted = value

        # Minimum check
        if "min" in rules and converted < rules["min"]:
            errors.append((field, "min"))

        # Maximum check
        if "max" in rules and converted > rules["max"]:
            errors.append((field, "max"))

        # Allowed values check
        if "allowed" in rules and value not in rules["allowed"]:
            errors.append((field, "allowed"))

    return errors


def validate_stage(df, stage):
    counts = Counter()
    rows_with_errors = 0

    for _, row in df.iterrows():
        errors = validate_record(row.to_dict(), SCHEMA)

        if errors:
            rows_with_errors += 1

        for field, rule in errors:
            counts[(field, rule)] += 1

    report = []

    for (field, rule), violations in counts.items():
        report.append({
            "stage": stage,
            "field": field,
            "rule": rule,
            "violations": violations
        })

    report.append({
        "stage": stage,
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": rows_with_errors
    })

    return report


def main():
    os.makedirs("outputs", exist_ok=True)

    # Validate raw subscriber data
    raw_df = pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    report = validate_stage(raw_df, "raw")

    # Validate cleaned data if it exists
    clean_path = "data/clean/subscribers.csv"

    if os.path.exists(clean_path):
        clean_df = pd.read_csv(
            clean_path,
            dtype=str,
            keep_default_na=False
        )

        report.extend(validate_stage(clean_df, "clean"))

    report_df = pd.DataFrame(
        report,
        columns=["stage", "field", "rule", "violations"]
    )

    report_df.to_csv(
        "outputs/validation_report.csv",
        index=False
    )

    print(report_df.to_string(index=False))
    print("\nValidation report created successfully!")


if __name__ == "__main__":
    main()

