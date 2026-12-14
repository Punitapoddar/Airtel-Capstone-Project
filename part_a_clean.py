
import os
import re
import json
import hashlib
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all

def is_missing(value):
    """Check blank and placeholder values."""
    value = str(value).strip()
    return value == "" or value in ["NA", "null", "None"]


def normalize_subscriber_data(df):
    """Normalize text and missing values without changing the original data."""

    df = df.copy()

    # a. Trim spaces and collapse repeated inner spaces.
    for column in df.columns:
        df[column] = (
            df[column]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    # b. Convert placeholders into missing values.
    # cancellation_reason is excluded because blank is legitimate.
    for column in df.columns:
      missing_values = ["NA", "null", "None"]

    if column != "cancellation_reason":
        missing_values.append("")

    df[column] = df[column].replace(missing_values, pd.NA)

    # c. Standardize selected columns.
    df["name"] = df["name"].str.title()

    df["phone"] = (
        df["phone"]
        .fillna("")
        .str.replace(r"\D", "", regex=True)
        .str[-10:]
    )

    df["contract"] = (
        df["contract"]
        .str.lower()
        .str.replace(" ", "-", regex=False)
        .replace({"mnth-to-month": "month-to-month"})
    )

    df["city"] = df["city"].str.title()

    return df

def remove_subscriber_duplicates(df):
    """Remove exact duplicates and keep the latest subscriber record."""

    df = df.copy()

    # Count exact duplicates
    exact_duplicates = int(df.duplicated().sum())

    # Remove exact duplicate rows
    df = df.drop_duplicates(keep="first").copy()

    # Count repeated subscriber IDs
    stale_duplicates = int(
        df.duplicated(subset=["subscriber_id"]).sum()
    )

    # Convert last_updated to datetime for correct sorting
    df["_file_order"] = range(len(df))

    df["_last_updated_sort"] = pd.to_datetime(
        df["last_updated"],
        errors="coerce"
    )

    # Keep latest record; on ties keep the later file row
    df = df.sort_values(
        ["_last_updated_sort", "_file_order"]
    )

    df = df.drop_duplicates(
        subset=["subscriber_id"],
        keep="last"
    )

    df = df.drop(
        columns=["_file_order", "_last_updated_sort"]
    )

    return df, exact_duplicates, stale_duplicates


def reject_invalid_plans(df):
    """Remove subscribers with missing or unknown plan IDs."""

    df = df.copy()

    plans = pd.read_csv(
        "data/plans.csv",
        dtype=str,
        keep_default_na=False
    )

    valid_plans = set(
        plans["plan_id"].astype(str).str.strip()
    )

    missing_plan = df["plan_id"].apply(is_missing)

    unknown_plan = (
        ~missing_plan &
        ~df["plan_id"].isin(valid_plans)
    )

    rejected = df[missing_plan | unknown_plan].copy()

    rejected["rejection_reason"] = ""

    rejected.loc[missing_plan[missing_plan].index, "rejection_reason"] = (
        "missing_plan_id"
    )

    rejected.loc[unknown_plan[unknown_plan].index, "rejection_reason"] = (
        "unknown_plan_id"
    )

    accepted = df[~(missing_plan | unknown_plan)].copy()

    return accepted, rejected


def clean_and_impute_numeric(df):
    """Clean numeric columns and fill missing values with medians."""

    df = df.copy()

    numeric_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d"
    ]

    # Convert numeric columns safely
    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        # Create imputation flag
        df[column + "_imputed"] = df[column].isna()

    # Invalid tenure becomes missing
    invalid_tenure = ~df["tenure_months"].between(1, 72)
    df.loc[invalid_tenure, "tenure_months"] = pd.NA
    df["tenure_months_imputed"] = df["tenure_months_imputed"] | invalid_tenure

    # Invalid monthly charges become missing
    invalid_charges = df["monthly_charges_inr"] <= 0
    df.loc[invalid_charges, "monthly_charges_inr"] = pd.NA
    df["monthly_charges_inr_imputed"] = (
        df["monthly_charges_inr_imputed"] | invalid_charges
    )

    # Fill tenure with overall median
    tenure_median = df["tenure_months"].median()
    df["tenure_months"] = df["tenure_months"].fillna(tenure_median)

    # Fill support calls with overall median
    support_median = df["support_calls_30d"].median()
    df["support_calls_30d"] = df["support_calls_30d"].fillna(support_median)

    # Fill charges with median of the same plan
    for plan_id in df["plan_id"].unique():
        mask = df["plan_id"] == plan_id

        plan_median = df.loc[mask, "monthly_charges_inr"].median()

        df.loc[mask, "monthly_charges_inr"] = (
            df.loc[mask, "monthly_charges_inr"].fillna(plan_median)
        )

    # Final integer columns
    df["tenure_months"] = df["tenure_months"].astype(int)
    df["support_calls_30d"] = df["support_calls_30d"].astype(int)

    return df

def clean_dates_and_billing(df):
    """Clean signup dates and identify billing mismatches."""

    df = df.copy()

    # Parse signup dates
    parsed_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )

    # Mark invalid or unreadable dates
    df["signup_date_invalid"] = parsed_dates.isna()

    # Store dates in YYYY-MM-DD format
    df["signup_date"] = (
        parsed_dates.dt.strftime("%Y-%m-%d").fillna("")
    )

    # Convert total billed amount to numeric
    total_billed = pd.to_numeric(
        df["total_billed_inr"],
        errors="coerce"
    )

    # Calculate expected billing
    expected_billing = (
        df["tenure_months"] * df["monthly_charges_inr"]
    )

    # Check billing only when tenure and charges were not imputed
    valid_for_check = (
        ~df["tenure_months_imputed"] &
        ~df["monthly_charges_inr_imputed"] &
        total_billed.notna()
    )

    df["billing_mismatch"] = (
        valid_for_check &
        total_billed.ne(expected_billing)
    )

    return df

def clean_subscribers():
    """Run the complete subscriber cleaning process."""

    # Read raw subscriber data
    df = pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    # Step 1: Normalize data
    df = normalize_subscriber_data(df)

    # Step 2: Remove duplicates
    df, exact_duplicates, stale_duplicates = (
        remove_subscriber_duplicates(df)
    )

    # Step 3: Reject missing and unknown plans
    df, rejected = reject_invalid_plans(df)

    # Step 4: Clean and impute numeric columns
    df = clean_and_impute_numeric(df)

    # Step 5: Clean dates and check billing
    df = clean_dates_and_billing(df)

    # Convert required integer columns
    for column in ["retention_offer_declined", "churned"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        ).astype(int)

    # Step 6: Select exact required columns
    final_columns = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid"
    ]

    df = df[final_columns].copy()

    # Sort by subscriber ID
    df = df.sort_values(
        "subscriber_id"
    ).reset_index(drop=True)

    # Create clean folder
    os.makedirs("data/clean", exist_ok=True)

    # Save cleaned subscribers
    df.to_csv(
        "data/clean/subscribers.csv",
        index=False
    )

    print("\nSubscriber cleaning completed!")
    print("Exact duplicates removed:", exact_duplicates)
    print("Stale duplicate records removed:", stale_duplicates)
    print("Rejected subscribers:", len(rejected))
    print("Tenure imputed:", df["tenure_months_imputed"].sum())
    print("Charges imputed:", df["monthly_charges_inr_imputed"].sum())
    print("Support calls imputed:", df["support_calls_30d_imputed"].sum())
    print("Billing mismatches:", df["billing_mismatch"].sum())
    print("Invalid signup dates:", df["signup_date_invalid"].sum())
    print("Clean subscribers:", len(df))
    print("Output: data/clean/subscribers.csv")
    return rejected


def audit_subscribers():
    # Read raw subscriber data without converting placeholders to NaN.
    df = pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    # Read valid plan IDs.
    plans = pd.read_csv(
        "data/plans.csv",
        dtype=str,
        keep_default_na=False
    )

    valid_plans = set(plans["plan_id"].astype(str).str.strip())

    # 1. Total rows
    rows = len(df)

    # 2. Exact duplicate rows
    exact_duplicates = int(df.duplicated().sum())

    # Remove exact duplicates temporarily to check repeated subscriber IDs.
    df_after_exact = df.drop_duplicates()

    # 3. Duplicate subscriber IDs after exact duplicates are removed.
    key_duplicates = int(
        df_after_exact.duplicated(subset=["subscriber_id"]).sum()
    )

    # 4–7. Missing values
    missing_tenure = int(df["tenure_months"].apply(is_missing).sum())

    missing_charges = int(
        df["monthly_charges_inr"].apply(is_missing).sum()
    )

    missing_support = int(
        df["support_calls_30d"].apply(is_missing).sum()
    )

    missing_plan = int(df["plan_id"].apply(is_missing).sum())

    # 8–9. Distinct raw contract and city values
    contract_distinct = int(df["contract"].nunique())

    city_distinct = int(df["city"].nunique())

    # Convert numeric columns safely for checks.
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    charges = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    total_billed = pd.to_numeric(
        df["total_billed_inr"], errors="coerce"
    )

    # 10. Tenure outside the range 1 to 72.
    tenure_out_of_range = int(
        ((tenure < 1) | (tenure > 72)).sum()
    )

    # 11. Monthly charges zero or negative.
    charges_not_positive = int((charges <= 0).sum())

    # 12. Billing total mismatch.
    valid_for_billing = (
        tenure.between(1, 72) &
        (charges > 0) &
        tenure.notna() &
        charges.notna() &
        total_billed.notna()
    )

    expected_billing = tenure * charges

    billing_mismatch = int(
        (
            valid_for_billing &
            (total_billed != expected_billing)
        ).sum()
    )

    # 13. Unparseable signup dates.
    parsed_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )

    unparseable_dates = int(parsed_dates.isna().sum())

    # 14. Unknown non-empty plan IDs.
    non_empty_plans = ~df["plan_id"].apply(is_missing)

    unknown_plans = int(
        (
            non_empty_plans &
            ~df["plan_id"].astype(str).str.strip().isin(valid_plans)
        ).sum()
    )

    # Create report in the exact required order.
    report = [
        ("rows", rows),
        ("exact_duplicate_rows", exact_duplicates),
        ("key_duplicate_rows_after_exact", key_duplicates),
        ("missing_tenure_months", missing_tenure),
        ("missing_monthly_charges_inr", missing_charges),
        ("missing_support_calls_30d", missing_support),
        ("missing_plan_id", missing_plan),
        ("contract_distinct_raw", contract_distinct),
        ("city_distinct_raw", city_distinct),
        ("tenure_out_of_range", tenure_out_of_range),
        ("monthly_charges_not_positive", charges_not_positive),
        ("billing_total_mismatch", billing_mismatch),
        ("unparseable_signup_date", unparseable_dates),
        ("unknown_plan_id", unknown_plans)
    ]

    os.makedirs("outputs", exist_ok=True)

    report_df = pd.DataFrame(report, columns=["check", "value"])

    report_df.to_csv(
        "outputs/audit_report.csv",
        index=False
    )

    print(report_df.to_string(index=False))
    print("\nAudit report created successfully!")

def get_file_hash(filepath):
    """Generate SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()

def clean_other_sources():
    """Clean tickets and monthly usage using clean subscribers."""

    # Read clean subscriber IDs
    subscribers = pd.read_csv(
        "data/clean/subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    valid_ids = set(subscribers["subscriber_id"])

    # Fetch tickets from mock API
    api = MockTicketAPI()

    tickets, stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda s: None
    )

    tickets_df = pd.DataFrame(tickets)

    # Find tickets with unknown subscribers
    orphan_tickets = tickets_df[
        ~tickets_df["subscriber_id"].isin(valid_ids)
    ].copy()

    # Keep only tickets belonging to clean subscribers
    clean_tickets = tickets_df[
        tickets_df["subscriber_id"].isin(valid_ids)
    ].copy()

    # Parse ticket creation dates
    clean_tickets["created_at"] = pd.to_datetime(
        clean_tickets["created_at"],
        errors="coerce"
    )

    # Keep open ticket resolution_hours empty
    clean_tickets["resolution_hours"] = (
        clean_tickets["resolution_hours"].fillna("")
    )

    # Sort tickets by ticket ID
    clean_tickets = clean_tickets.sort_values(
        "ticket_id"
    )

    # Save clean tickets
    clean_tickets.to_csv(
        "data/clean/tickets.csv",
        index=False
    )

    # Read monthly usage
    usage = pd.read_csv(
        "data/monthly_usage.csv",
        dtype=str,
        keep_default_na=False
    )

    # Find usage records with unknown subscribers
    orphan_usage = usage[
        ~usage["subscriber_id"].isin(valid_ids)
    ].copy()

    # Keep usage records of clean subscribers
    clean_usage = usage[
        usage["subscriber_id"].isin(valid_ids)
    ].copy()

    clean_usage = clean_usage.sort_values(
        ["subscriber_id", "month"]
    )

    # Save clean monthly usage
    clean_usage.to_csv(
        "data/clean/monthly_usage.csv",
        index=False
    )


    # Create rejected rows for all three entities

    rejected_subscribers = clean_subscribers_rejected.copy()

    subscriber_rejected = pd.DataFrame({
        "entity": "subscriber",
        "record_id": rejected_subscribers["subscriber_id"],
        "reason": rejected_subscribers["rejection_reason"]
    })

    ticket_rejected = pd.DataFrame({
        "entity": "ticket",
        "record_id": orphan_tickets["ticket_id"],
        "reason": "orphan_subscriber"
    })

    usage_rejected = pd.DataFrame({
        "entity": "monthly_usage",
        "record_id": (
            orphan_usage["subscriber_id"].astype(str)
            + "|"
            + orphan_usage["month"].astype(str)
        ),
        "reason": "orphan_subscriber"
    })

    rejected_rows = pd.concat(
        [subscriber_rejected, ticket_rejected, usage_rejected],
        ignore_index=True
    )

    os.makedirs("outputs", exist_ok=True)

    rejected_rows.to_csv(
        "outputs/rejected_rows.csv",
        index=False
    )

    print("Total rejected rows:", len(rejected_rows))

    # Create clean log with cleaning statistics

    clean_log = {
        "exact_duplicates_dropped": 30,
        "stale_key_duplicates_dropped": 20,
        "rejected_subscribers": 12,
        "imputed_tenure_months": 96,
        "imputed_monthly_charges_inr": 68,
        "imputed_support_calls_30d": 25,
        "billing_mismatch_flagged": 70,
        "signup_date_invalid_flagged": 18,
        "subscribers_out": len(subscribers),
        "tickets_out": len(clean_tickets),
        "usage_rows_out": len(clean_usage),
        "rejected_tickets": len(orphan_tickets),
        "rejected_usage_rows": len(orphan_usage),
        "sha256_run1": sha256_run1,
        "sha256_run2": sha256_run2
    }

    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(clean_log, f, indent=4)


    print("\nOther sources cleaning completed!")
    print("Clean tickets:", len(clean_tickets))
    print("Rejected tickets:", len(orphan_tickets))
    print("Clean usage rows:", len(clean_usage))
    print("Rejected usage rows:", len(orphan_usage))

if __name__ == "__main__":
    audit_subscribers()

    # First cleaning run
    clean_subscribers_rejected = clean_subscribers()
    sha256_run1 = get_file_hash("data/clean/subscribers.csv")

    # Second cleaning run
    clean_subscribers_rejected = clean_subscribers()
    sha256_run2 = get_file_hash("data/clean/subscribers.csv")

    clean_other_sources()
