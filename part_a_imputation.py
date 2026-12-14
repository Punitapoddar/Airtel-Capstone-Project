import random
import pandas as pd
import numpy as np
import os
# Load cleaned subscriber data

df = pd.read_csv(
    "data/clean/subscribers.csv",
    dtype=str,
    keep_default_na=False
)

print("Total subscribers:", len(df))
print(df.head())
# Select subscribers with valid original monthly charges

valid_df = df[
    df["monthly_charges_inr_imputed"] == "False"
].copy()

valid_df["monthly_charges_inr"] = pd.to_numeric(
    valid_df["monthly_charges_inr"],
    errors="coerce"
)

valid_df = valid_df.dropna(
    subset=["monthly_charges_inr"]
)

valid_df = valid_df.sort_values(
    "subscriber_id"
).reset_index(drop=True)

print("Valid original charges:", len(valid_df))
print(valid_df[["subscriber_id", "plan_id", "monthly_charges_inr"]].head())
# Randomly select 200 subscribers

rng = random.Random(7)

selected_indices = rng.sample(
    range(len(valid_df)),
    200
)

# Keep original charges for checking accuracy
actual_values = valid_df.loc[
    selected_indices,
    "monthly_charges_inr"
].copy()

# Hide the selected charges
experiment_df = valid_df.copy()

experiment_df.loc[
    selected_indices,
    "monthly_charges_inr"
] = np.nan

print("Hidden charges:", experiment_df["monthly_charges_inr"].isna().sum())
print("Actual values saved:", len(actual_values))
# Calculate global mean and median

global_mean = experiment_df["monthly_charges_inr"].mean()

global_median = experiment_df["monthly_charges_inr"].median()

print("Global Mean:", global_mean)
print("Global Median:", global_median)
# Calculate median charges for each plan

plan_medians = experiment_df.groupby(
    "plan_id"
)["monthly_charges_inr"].median()

print("Plan-wise Median:")
print(plan_medians)
# Predict hidden charges using three strategies

actual = actual_values.values

# Strategy 1: Global Mean
pred_global_mean = np.full(200, global_mean)

# Strategy 2: Global Median
pred_global_median = np.full(200, global_median)

# Strategy 3: Plan-wise Median
selected_plans = experiment_df.loc[
    selected_indices, "plan_id"
]

pred_plan_median = selected_plans.map(
    plan_medians
).values

# Calculate Mean Absolute Error
mae_global_mean = np.mean(
    np.abs(actual - pred_global_mean)
)

mae_global_median = np.mean(
    np.abs(actual - pred_global_median)
)

mae_plan_median = np.mean(
    np.abs(actual - pred_plan_median)
)

print("Global Mean MAE:", round(mae_global_mean, 2))
print("Global Median MAE:", round(mae_global_median, 2))
print("Plan Median MAE:", round(mae_plan_median, 2))
# Create experiment results

results = pd.DataFrame({
    "strategy": [
        "global_mean",
        "global_median",
        "plan_median"
    ],
    "mae_inr": [
        round(mae_global_mean, 2),
        round(mae_global_median, 2),
        round(mae_plan_median, 2)
    ]
})

# Create outputs folder
os.makedirs("outputs", exist_ok=True)

# Save CSV file
results.to_csv(
    "outputs/imputation_experiment.csv",
    index=False
)

print("\nImputation experiment completed!")
print(results)