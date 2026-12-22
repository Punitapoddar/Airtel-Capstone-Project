# SQLite ROUND uses half-away-from-zero, while pandas uses
# half-to-even. Therefore, exact half-way values can differ by 0.01.
# We compare numeric values using tolerance 0.01 + 1e-9.

import os
import time
import sqlite3
import pandas as pd
import numpy as np
import duckdb

os.makedirs("outputs", exist_ok=True)

# Connect to SQLite database
con = sqlite3.connect("data/care.db")

# Load clean datasets
subscribers = pd.read_csv("data/clean/subscribers.csv")
plans = pd.read_csv("data/plans.csv")
tickets = pd.read_csv("data/clean/tickets.csv")
usage = pd.read_csv("data/clean/monthly_usage.csv")

# Load SQL query results
q02_sql = pd.read_csv("outputs/sql_q02_plan_summary.csv")
q03_sql = pd.read_csv("outputs/sql_q03_plan_leftjoin.csv")
q05_sql = pd.read_csv("outputs/sql_q05_set_operations.csv")
q07_sql = pd.read_csv("outputs/sql_q07_top_per_city.csv")
q08_sql = pd.read_csv("outputs/sql_q08_usage_trend.csv")

print("All datasets and SQL outputs loaded successfully!")
# q02: Recalculate plan summary using pandas

q02_pandas = (
    subscribers
    .merge(plans[["plan_id", "plan_name"]], on="plan_id", how="inner")
    .groupby(["plan_id", "plan_name"], as_index=False)
    .agg(
        subscriber_count=("subscriber_id", "count"),
        avg_monthly_charges_inr=("monthly_charges_inr", "mean"),
        churn_percentage=("churned", lambda x: x.mean() * 100)
    )
)

q02_pandas["avg_monthly_charges_inr"] = (
    q02_pandas["avg_monthly_charges_inr"].round(2)
)

q02_pandas["churn_percentage"] = (
    q02_pandas["churn_percentage"].round(2)
)

print("\nPandas q02 result:")
print(q02_pandas.head())
# q03: Recalculate plan counts using pandas LEFT JOIN

q03_pandas = (
    plans[["plan_id", "plan_name"]]
    .merge(
        subscribers.groupby("plan_id").size().reset_index(name="subscriber_count"),
        on="plan_id",
        how="left"
    )
)

q03_pandas["subscriber_count"] = (
    q03_pandas["subscriber_count"].fillna(0).astype(int)
)

print("\nPandas q03 result:")
print(q03_pandas)
# q05: Recalculate set operation counts using pandas

# q05: Recalculate set operations using pandas

billing = set(
    tickets.loc[
        tickets["category"] == "billing",
        "subscriber_id"
    ].dropna().unique()
)

router = set(
    tickets.loc[
        tickets["category"] == "router",
        "subscriber_id"
    ].dropna().unique()
)

q05_pandas = pd.DataFrame([{
    "n_union_all": len(billing) + len(router),
    "n_union": len(billing | router),
    "n_intersect": len(billing & router),
    "n_billing_only": len(billing - router)
}])

print("\nPandas q05 result:")
print(q05_pandas)

# q07: Recalculate top 3 subscribers per city

q07_pandas = subscribers.copy()

q07_pandas = q07_pandas.sort_values(
    ["city", "monthly_charges_inr", "subscriber_id"],
    ascending=[True, False, True]
)

q07_pandas["row_num"] = (
    q07_pandas.groupby("city").cumcount() + 1
)

q07_pandas["rnk"] = (
    q07_pandas.groupby("city")["monthly_charges_inr"]
    .rank(method="min", ascending=False)
)

q07_pandas["dense_rnk"] = (
    q07_pandas.groupby("city")["monthly_charges_inr"]
    .rank(method="dense", ascending=False)
)

q07_pandas["city_avg_charges_inr"] = (
    q07_pandas.groupby("city")["monthly_charges_inr"]
    .transform("mean").round(2)
)

q07_pandas = q07_pandas[
    q07_pandas["row_num"] <= 3
][[
    "city", "subscriber_id", "monthly_charges_inr",
    "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"
]]

print("\nPandas q07 result:")
print(q07_pandas.head(10))
# q08: Recalculate usage trend using pandas

usage_sorted = usage.sort_values(
    ["subscriber_id", "month"]
).copy()

usage_sorted["previous_month_usage"] = (
    usage_sorted.groupby("subscriber_id")["data_gb"].shift(1)
)

usage_sorted["moving_average"] = (
    usage_sorted.groupby("subscriber_id")["data_gb"]
    .transform(lambda x: x.rolling(3, min_periods=3).mean())
)

q08_pandas = usage_sorted[
    usage_sorted["month"] == usage_sorted["month"].max()
].copy()

q08_pandas["usage_change_pct"] = (
    (q08_pandas["data_gb"] - q08_pandas["previous_month_usage"])
    / q08_pandas["previous_month_usage"] * 100
).round(2)

q08_pandas["usage_3m_avg_gb"] = q08_pandas["moving_average"].round(2)

q08_pandas = q08_pandas[[
    "subscriber_id", "data_gb", "previous_month_usage",
    "usage_change_pct", "usage_3m_avg_gb"
]]
# Rename columns to match SQLite output

q08_pandas = q08_pandas.rename(columns={
    "data_gb": "usage_oct_gb",
    "previous_month_usage": "usage_sep_gb"
})

print("\nPandas q08 result:")
print(q08_pandas.head())

# DuckDB: Recalculate q07 top subscribers per city

duck = duckdb.connect()

duck.register("subscribers", subscribers)

q07_duckdb = duck.execute("""
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,

        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id
        ) AS row_num,

        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,

        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,

        ROUND(
            AVG(monthly_charges_inr) OVER (
                PARTITION BY city
            ), 2
        ) AS city_avg_charges_inr

    FROM subscribers
    QUALIFY row_num <= 3
    ORDER BY city, row_num
""").df()

print("\nDuckDB q07 result:")
print(q07_duckdb.head(10))

duck.close()

# q01: Count rows without LIMIT and OFFSET

q01_unpaged = con.execute("""
    SELECT COUNT(*)
    FROM subscribers
    WHERE city IN ('Delhi', 'Pune')
      AND monthly_charges_inr BETWEEN 600 AND 900
      AND name LIKE 'A%'
""").fetchone()[0]

with open("outputs/q01_unpaged_rows.txt", "w") as f:
    f.write(str(q01_unpaged))

print("\nq01 unpaged row count:", q01_unpaged)

# Reconciliation: Compare SQLite, Pandas and DuckDB

def compare_results(sql_df, other_df):
    sql_df = sql_df.reset_index(drop=True).copy()
    other_df = other_df.reset_index(drop=True).copy()

    if list(sql_df.columns) != list(other_df.columns):
        return False

    if sql_df.shape != other_df.shape:
        return False

    for col in sql_df.columns:
        if pd.api.types.is_numeric_dtype(sql_df[col]):
            a = pd.to_numeric(sql_df[col], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(other_df[col], errors="coerce").to_numpy(dtype=float)

            if not np.all(
                np.isclose(a, b, atol=0.01 + 1e-9, rtol=0, equal_nan=True)
            ):
                return False
        else:
            if not sql_df[col].fillna("").equals(other_df[col].fillna("")):
                return False

    return True


# Compare all five Pandas queries
comparison_rows = []

comparisons = [
    ("q02", q02_sql, q02_pandas),
    ("q03", q03_sql, q03_pandas),
    ("q05", q05_sql, q05_pandas),
    ("q07", q07_sql, q07_pandas),
    ("q08", q08_sql, q08_pandas),
]

for query, sql_df, other_df in comparisons:
    match = compare_results(sql_df, other_df)

    comparison_rows.append({
        "query": query,
        "engine": "pandas",
        "rows_sql": len(sql_df),
        "rows_other": len(other_df),
        "match": match
    })

# Compare SQLite q07 with DuckDB q07
match = compare_results(q07_sql, q07_duckdb)

comparison_rows.append({
    "query": "q07",
    "engine": "duckdb",
    "rows_sql": len(q07_sql),
    "rows_other": len(q07_duckdb),
    "match": match
})

reconciliation = pd.DataFrame(comparison_rows)

reconciliation.to_csv(
    "outputs/sql_pandas_reconciliation.csv",
    index=False
)

print("\nSQL and Pandas reconciliation:")
print(reconciliation)

print("\nReconciliation CSV saved successfully!")


# -----------------------------------------
# ENGINE EXECUTION TIME COMPARISON
# -----------------------------------------

import re
import time

# Read exact q07 and q08 SQL queries from queries.sql
with open("queries.sql", "r", encoding="utf-8") as file:
    sql_file = file.read()

def get_sql_query(query_name):
    pattern = rf"(?m)^-- name: {query_name}\s*$"
    matches = list(re.finditer(pattern, sql_file))

    if not matches:
        raise ValueError(f"{query_name} not found in queries.sql")

    # Use the last matching marker (q07 has a duplicate marker)
    start = matches[-1].end()
    next_marker = re.search(r"(?m)^-- name: ", sql_file[start:])

    if next_marker:
        end = start + next_marker.start()
    else:
        end = len(sql_file)

    return sql_file[start:end].strip().rstrip(";") + ";"


q07_sql_text = get_sql_query("q07_top_per_city")
q08_sql_text = get_sql_query("q08_usage_trend")

timing_results = []


def record_time(engine, query_name, function):
    start = time.perf_counter()
    function()
    elapsed = time.perf_counter() - start

    timing_results.append({
        "engine": engine,
        "query": query_name,
        "seconds": round(elapsed, 6)
    })


# SQLite timings
record_time(
    "SQLite",
    "q07",
    lambda: pd.read_sql_query(q07_sql_text, con)
)

record_time(
    "SQLite",
    "q08",
    lambda: pd.read_sql_query(q08_sql_text, con)
)


# Pandas q07 timing
def pandas_q07():
    df = subscribers.copy()

    df = df.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True]
    )

    df["row_num"] = df.groupby("city").cumcount() + 1
    df["rnk"] = df.groupby("city")["monthly_charges_inr"].rank(
        method="min", ascending=False
    )
    df["dense_rnk"] = df.groupby("city")["monthly_charges_inr"].rank(
        method="dense", ascending=False
    )
    df["city_avg_charges_inr"] = (
        df.groupby("city")["monthly_charges_inr"]
        .transform("mean").round(2)
    )

    return df[df["row_num"] <= 3]


# Pandas q08 timing
def pandas_q08():
    df = usage.sort_values(
        ["subscriber_id", "month"]
    ).copy()

    grouped = df.groupby("subscriber_id")["data_gb"]

    df["previous_month_usage"] = grouped.shift(1)
    df["moving_average"] = grouped.transform(
        lambda x: x.rolling(3, min_periods=1).mean()
    )

    latest_month = df["month"].max()
    return df[df["month"] == latest_month]


record_time("Pandas", "q07", pandas_q07)
record_time("Pandas", "q08", pandas_q08)


# DuckDB timings
duck_time = duckdb.connect()
duck_time.register("subscribers", subscribers)
duck_time.register("monthly_usage", usage)

duck_q07 = """
WITH ranked AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id
        ) AS row_num,
        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,
        ROUND(AVG(monthly_charges_inr) OVER (
            PARTITION BY city
        ), 2) AS city_avg_charges_inr
    FROM subscribers
)
SELECT *
FROM ranked
WHERE row_num <= 3
ORDER BY city, row_num
"""

duck_q08 = """
WITH usage_calculations AS (
    SELECT
        subscriber_id,
        month,
        data_gb,
        LAG(data_gb) OVER (
            PARTITION BY subscriber_id ORDER BY month
        ) AS previous_month_usage,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS moving_average
    FROM monthly_usage
)
SELECT
    subscriber_id,
    ROUND(data_gb, 2) AS usage_oct_gb,
    ROUND(previous_month_usage, 2) AS usage_sep_gb,
    ROUND(
        (data_gb - previous_month_usage)
        * 100.0 / NULLIF(previous_month_usage, 0), 2
    ) AS usage_change_pct,
    ROUND(moving_average, 2) AS usage_3m_avg_gb
FROM usage_calculations
WHERE month = '2026-10'
ORDER BY subscriber_id
"""

record_time(
    "DuckDB",
    "q07",
    lambda: duck_time.execute(duck_q07).df()
)

record_time(
    "DuckDB",
    "q08",
    lambda: duck_time.execute(duck_q08).df()
)

duck_time.close()


# Save engine comparison results
engine_comparison = pd.DataFrame(timing_results)

engine_comparison = engine_comparison[
    ["engine", "query", "seconds"]
]

engine_comparison.to_csv(
    "outputs/engine_comparison.csv",
    index=False
)

print("\nEngine comparison:")
print(engine_comparison)
print("\nEngine comparison CSV saved successfully!")
