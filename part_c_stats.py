from scipy import stats
import pandas as pd
import numpy as np
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load tickets data
tickets = pd.read_csv(BASE_DIR / "data" / "clean" / "tickets.csv")

# Keep only closed tickets (non-missing resolution_hours)
tickets["resolution_hours"] = pd.to_numeric(
    tickets["resolution_hours"], errors="coerce"
)

df = tickets.dropna(subset=["resolution_hours"]).copy()

# Resolution hours
values = df["resolution_hours"]

# Task 1: Descriptive statistics
descriptives = pd.DataFrame({
    "metric": [
        "n",
        "mean",
        "median",
        "std_sample",
        "std_population",
        "skew",
        "q1",
        "q3"
    ],
    "value": [
        len(values),
        values.mean(),
        values.median(),
        values.std(ddof=1),
        values.std(ddof=0),
        values.skew(),
        values.quantile(0.25),
        values.quantile(0.75)
    ]
})

descriptives.to_csv(OUTPUT_DIR / "descriptives.csv", index=False)

# Outlier detection
q1 = values.quantile(0.25)
q3 = values.quantile(0.75)
iqr = q3 - q1

outlier_results = []

for multiplier in [1.0, 1.5, 3.0]:
    upper_fence = q3 + multiplier * iqr
    count = (values > upper_fence).sum()

    outlier_results.append({
        "method": "IQR",
        "parameter": multiplier,
        "count": count
    })

# Z-score method using population standard deviation
population_std = values.std(ddof=0)
population_mean = values.mean()

z_scores = (values - population_mean) / population_std
z_count = (z_scores.abs() > 3).sum()

outlier_results.append({
    "method": "z_score",
    "parameter": 3,
    "count": z_count
})

outliers = pd.DataFrame(outlier_results)
outliers.to_csv(OUTPUT_DIR / "outliers.csv", index=False)

print("TASK 1 COMPLETED!")
print("\nDescriptive Statistics:")
print(descriptives)

print("\nOutlier Results:")
print(outliers)

print("\nFiles saved in outputs folder.")

# ==========================================
# TASK 2: SAMPLING METHODS AND CLT
# ==========================================

# Population mean
population_mean = values.mean()

# Function to calculate City Total Variation Distance
def calculate_city_tvd(sample, population):
    population_share = population["city"].value_counts(normalize=True)
    sample_share = sample["city"].value_counts(normalize=True)

    all_cities = population_share.index.union(sample_share.index)

    population_share = population_share.reindex(all_cities, fill_value=0)
    sample_share = sample_share.reindex(all_cities, fill_value=0)

    return 0.5 * np.abs(sample_share - population_share).sum()


# Sampling method 1: Simple Random Sampling
srs_sample = df.sample(n=400, random_state=7)

# Sampling method 2: Stratified Sampling by city
stratified_sample = (
    df.groupby("city", group_keys=False)
    .sample(frac=400 / len(df), random_state=7)
)

# Sampling method 3: Convenience Sampling
convenience_sample = (
    df.sort_values(["city", "ticket_id"])
    .head(400)
)


# Calculate sampling results
sampling_results = []

samples = {
    "SRS": srs_sample,
    "Stratified": stratified_sample,
    "Convenience": convenience_sample
}

for method, sample in samples.items():

    sample_mean = sample["resolution_hours"].mean()

    mean_error = abs(sample_mean - population_mean)

    city_tvd = calculate_city_tvd(sample, df)

    sampling_results.append({
        "method": method,
        "n": len(sample),
        "mean_error": mean_error,
        "city_tvd": city_tvd
    })


sampling_df = pd.DataFrame(sampling_results)

sampling_df.to_csv(
    OUTPUT_DIR / "sampling.csv",
    index=False
)


# Central Limit Theorem simulation
rng = np.random.default_rng(42)

sample_means = []

for i in range(500):
    sample = rng.choice(
        values.to_numpy(),
        size=50,
        replace=True
    )

    sample_means.append(sample.mean())


# Calculate CLT statistics
empirical_sd = np.std(sample_means, ddof=1)

theoretical_se = values.std(ddof=0) / np.sqrt(50)

ratio = empirical_sd / theoretical_se

skew_of_means = pd.Series(sample_means).skew()

skew_of_population = values.skew()


clt_results = {
    "empirical_sd_of_means": float(empirical_sd),
    "theoretical_se": float(theoretical_se),
    "ratio": float(ratio),
    "skew_of_means": float(skew_of_means),
    "skew_of_population": float(skew_of_population)
}


import json

with open(OUTPUT_DIR / "clt.json", "w") as file:
    json.dump(clt_results, file, indent=4)


print("\nTASK 2 COMPLETED!")

print("\nSampling Results:")
print(sampling_df)

print("\nCLT Results:")
print(clt_results)

print("\nTask 2 files saved in outputs folder.")

# ==========================================
# TASK 3: HYPOTHESIS TESTING
# ==========================================

alpha = 0.05

test_results = []

# Helper function
def save_test(test_id, description, statistic, df_value, p_value):

    decision = (
        "reject_H0"
        if p_value < alpha
        else "fail_to_reject_H0"
    )

    test_results.append({
        "test_id": test_id,
        "description": description,
        "statistic": statistic,
        "df": df_value,
        "p_value": p_value,
        "decision": decision
    })


# ------------------------------------------
# T1: One Sample T-Test
# H0: Population mean = 24
# ------------------------------------------

n = len(values)
mean_value = values.mean()
sample_std = values.std(ddof=1)

t1_stat = (
    (mean_value - 24) /
    (sample_std / np.sqrt(n))
)

t1_p = 2 * stats.t.sf(abs(t1_stat), df=n - 1)

save_test(
    "T1",
    "One sample t-test: mean = 24",
    t1_stat,
    n - 1,
    t1_p
)


# ------------------------------------------
# T2: Weekday vs Weekend
# ------------------------------------------

tickets["created_at"] = pd.to_datetime(
    tickets["created_at"],
    errors="coerce"
)

tickets["day"] = tickets["created_at"].dt.dayofweek

weekday = tickets[
    (tickets["day"] < 5) &
    (tickets["resolution_hours"].notna())
]["resolution_hours"]

weekend = tickets[
    (tickets["day"] >= 5) &
    (tickets["resolution_hours"].notna())
]["resolution_hours"]

n1 = len(weekday)
n2 = len(weekend)

mean1 = weekday.mean()
mean2 = weekend.mean()

s1 = weekday.var(ddof=1)
s2 = weekend.var(ddof=1)

t2_stat = (mean1 - mean2) / np.sqrt(
    s1 / n1 + s2 / n2
)

t2_df = n1 + n2 - 2

t2_p = 2 * stats.t.sf(abs(t2_stat), df=t2_df)

save_test(
    "T2",
    "Weekday vs Weekend resolution time",
    t2_stat,
    t2_df,
    t2_p
)


# ------------------------------------------
# T3: Paired T-Test for Agents
# ------------------------------------------

agents = pd.read_csv(BASE_DIR / "data" / "agents.csv")

before = agents["hours_before"]
after = agents["hours_after"]

differences = before - after

n3 = len(differences)

t3_stat = (
    differences.mean() /
    (differences.std(ddof=1) / np.sqrt(n3))
)

t3_p = 2 * stats.t.sf(abs(t3_stat), df=n3 - 1)

save_test(
    "T3",
    "Paired t-test: hours before vs after",
    t3_stat,
    n3 - 1,
    t3_p
)


# ------------------------------------------
# T4: One-Way ANOVA
# Four Metro Cities
# ------------------------------------------

metro_cities = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai"
]

metro_data = [
    df.loc[
        df["city"] == city,
        "resolution_hours"
    ]
    for city in metro_cities
]

f_stat, t4_p = stats.f_oneway(*metro_data)

t4_df = len(metro_cities) - 1

save_test(
    "T4",
    "One-way ANOVA: resolution time across metro cities",
    f_stat,
    t4_df,
    t4_p
)


# ------------------------------------------
# T5: Chi-Square Test
# City vs Channel
# ------------------------------------------

metro_tickets = df[df["city"].isin(metro_cities)]

contingency_table = pd.crosstab(
    metro_tickets["city"],
    metro_tickets["channel"]
)

chi_stat, t5_p, chi_df, expected = stats.chi2_contingency(
    contingency_table,
    correction=False
)

save_test(
    "T5",
    "Chi-square test: metro city vs channel",
    chi_stat,
    chi_df,
    t5_p
)


# ------------------------------------------
# Save Hypothesis Test Results
# ------------------------------------------

hypothesis_df = pd.DataFrame(test_results)

hypothesis_df.to_csv(
    OUTPUT_DIR / "hypothesis_tests.csv",
    index=False
)

print("\nTASK 3 COMPLETED!")

print("\nHypothesis Testing Results:")
print(hypothesis_df.to_string(index=False))

print("\nSaved: outputs/hypothesis_tests.csv")

# ==========================================
# TASK 4: CONFIDENCE INTERVALS
# ==========================================

ci_results = []

for city in metro_cities:

    city_values = df.loc[
        df["city"] == city,
        "resolution_hours"
    ]

    n = len(city_values)
    mean = city_values.mean()
    std = city_values.std(ddof=1)

    standard_error = std / np.sqrt(n)

    critical_value = stats.t.ppf(
        0.975,
        df=n - 1
    )

    margin_error = critical_value * standard_error

    ci_results.append({
        "city": city,
        "n": n,
        "mean": mean,
        "ci_low": mean - margin_error,
        "ci_high": mean + margin_error
    })


ci_df = pd.DataFrame(ci_results)

ci_df.to_csv(
    OUTPUT_DIR / "confidence_intervals.csv",
    index=False
)


# ==========================================
# TASK 4: TYPE I ERROR AND POWER SIMULATION
# ==========================================

error_results = []

population_values = values.to_numpy()
population_mean = values.mean()

for true_mean, sample_size in [
    (24, 40),
    (28, 40),
    (24, 160),
    (28, 160)
]:

    # Shift population to the specified true mean
    shifted_values = (
        population_values
        - population_mean
        + true_mean
    )

    rng = np.random.default_rng(11)

    rejections = 0
    simulations = 2000

    critical_value = stats.t.ppf(
        0.975,
        df=sample_size - 1
    )

    for _ in range(simulations):

        sample = rng.choice(
            shifted_values,
            size=sample_size,
            replace=True
        )

        sample_mean = sample.mean()
        sample_std = sample.std(ddof=1)

        t_stat = (
            (sample_mean - 24)
            / (sample_std / np.sqrt(sample_size))
        )

        if abs(t_stat) > critical_value:
            rejections += 1

    rejection_rate = rejections / simulations

    error_results.append({
        "true_mean": true_mean,
        "sample_size": sample_size,
        "rejection_rate": rejection_rate
    })


error_df = pd.DataFrame(error_results)

error_df.to_csv(
    OUTPUT_DIR / "error_rates.csv",
    index=False
)


print("\nTASK 4 COMPLETED!")

print("\nConfidence Intervals:")
print(ci_df.to_string(index=False))

print("\nError Rates:")
print(error_df.to_string(index=False))

print("\nTask 4 files saved in outputs folder.")