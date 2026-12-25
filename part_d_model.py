
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Paths
OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)

# Load subscriber features without changing row order
df = pd.read_csv(OUTPUT / "subscriber_features.csv")

# Candidate features
numeric_features = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]

categorical_features = ["line", "contract"]
candidate_features = numeric_features + categorical_features

# Fill ticket-count missing values with zero
df["tickets_90d"] = df["tickets_90d"].fillna(0)
df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

# Encode categorical features before splitting
X = pd.get_dummies(
    df[candidate_features],
    columns=categorical_features,
    drop_first=True
).astype(float)

y = df["churned"].astype(int)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Lazy baseline: predict no churn for everyone
lazy_predictions = [0] * len(y_test)

lazy_accuracy = sum(
    actual == predicted
    for actual, predicted in zip(y_test, lazy_predictions)
) / len(y_test)

lazy_recall = 0.0

# Save baseline results
baseline = {
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "train_churners": int(y_train.sum()),
    "test_churners": int(y_test.sum()),
    "lazy_accuracy": float(lazy_accuracy),
    "lazy_recall": float(lazy_recall),
}

with open(OUTPUT / "split_and_baseline.json", "w") as f:
    json.dump(baseline, f, indent=4)

print("TASK 1 COMPLETED")
print(json.dumps(baseline, indent=4))
print("Encoded feature columns:", X.shape[1])



# ==============================
# TASK 2: DATA LEAKAGE CHECK
# ==============================

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# Create leakage indicator for cancellation reason
df["cancellation_reason_flag"] = (
    df["cancellation_reason"].fillna("").astype(str).str.strip().ne("")
).astype(int)

leakage_features = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
    "retention_offer_declined",
    "cancellation_reason_flag",
]

# Single-feature leakage scan on all rows
leakage_rows = []

for feature in leakage_features:
    values = pd.to_numeric(df[feature], errors="coerce")
    values = values.fillna(values.median())

    auc = roc_auc_score(y, values)
    direction_free_auc = max(auc, 1 - auc)

    leakage_rows.append({
        "feature": feature,
        "single_feature_auc": direction_free_auc,
        "flagged": direction_free_auc >= 0.90,
    })

leakage_scan = pd.DataFrame(leakage_rows)
leakage_scan.to_csv(OUTPUT / "leakage_scan.csv", index=False)

# Compare clean model and model with leakage features
leakage_model_rows = []

clean_X = X.copy()

leak_X = clean_X.copy()
leak_X["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
leak_X["cancellation_reason_flag"] = df["cancellation_reason_flag"].astype(float)

for variant, features in [
    ("clean", clean_X),
    ("with_leaks", leak_X),
]:
    Xtr = features.loc[X_train.index]
    Xte = features.loc[X_test.index]

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42)
    )

    model.fit(Xtr, y_train)

    probabilities = model.predict_proba(Xte)[:, 1]
    test_auc = roc_auc_score(y_test, probabilities)

    coefficients = model.named_steps["logisticregression"].coef_[0]
    absolute_coefficients = np.abs(coefficients)

    largest_coefficient = float(absolute_coefficients.max())

    other_coefficients = absolute_coefficients[
        absolute_coefficients != absolute_coefficients.max()
    ]

    median_other = float(np.median(other_coefficients))

    leakage_model_rows.append({
        "variant": variant,
        "test_auc": float(test_auc),
        "largest_abs_coefficient": largest_coefficient,
        "median_abs_other_coefficients": median_other,
    })

leakage_comparison = pd.DataFrame(leakage_model_rows)
leakage_comparison.to_csv(
    OUTPUT / "leakage_model_comparison.csv",
    index=False
)

print("\nTASK 2 COMPLETED")

print("\nLeakage Scan:")
print(leakage_scan.to_string(index=False))

print("\nLeakage Model Comparison:")
print(leakage_comparison.to_string(index=False))


# ==============================
# TASK 3: MODEL COMPARISON
# ==============================

import time

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# Five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define all 16 models
models = {
    "lr": LogisticRegression(max_iter=1000, random_state=42),

    "knn_k3": KNeighborsClassifier(n_neighbors=3),
    "knn_k5": KNeighborsClassifier(n_neighbors=5),
    "knn_k7": KNeighborsClassifier(n_neighbors=7),
    "knn_k9": KNeighborsClassifier(n_neighbors=9),
    "knn_k11": KNeighborsClassifier(n_neighbors=11),
    "knn_k7_manhattan": KNeighborsClassifier(
        n_neighbors=7,
        p=1
    ),

    "dt_entropy": DecisionTreeClassifier(
        criterion="entropy",
        random_state=42
    ),
    "dt_gini": DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    ),
    "dt_entropy_d4": DecisionTreeClassifier(
        criterion="entropy",
        max_depth=4,
        random_state=42
    ),

    "rf10": RandomForestClassifier(
        n_estimators=10,
        random_state=42
    ),
    "rf20": RandomForestClassifier(
        n_estimators=20,
        random_state=42
    ),
    "rf50": RandomForestClassifier(
        n_estimators=50,
        random_state=42
    ),
    "rf100": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "gb_lr0.1": GradientBoostingClassifier(
        learning_rate=0.1,
        max_depth=3,
        n_estimators=100,
        random_state=42
    ),
    "gb_lr0.5": GradientBoostingClassifier(
        learning_rate=0.5,
        max_depth=3,
        n_estimators=100,
        random_state=42
    ),
}

# Evaluate models using training data only
model_rows = []

for name, classifier in models.items():

    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        classifier
    )

    start_time = time.perf_counter()

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=["f1", "roc_auc", "accuracy"],
        return_train_score=True,
        n_jobs=-1
    )

    elapsed = time.perf_counter() - start_time

    auc_mean = scores["test_roc_auc"].mean()
    auc_std = scores["test_roc_auc"].std(ddof=1)

    model_rows.append({
        "model": name,
        "cv_f1_mean": scores["test_f1"].mean(),
        "cv_f1_std": scores["test_f1"].std(ddof=1),
        "cv_auc_mean": auc_mean,
        "cv_auc_std": auc_std,
        "cv_auc_low": auc_mean - 2 * auc_std,
        "cv_auc_high": auc_mean + 2 * auc_std,
        "cv_accuracy_mean": scores["test_accuracy"].mean(),
        "train_accuracy_mean": scores["train_accuracy"].mean(),
        "fit_seconds_mean": scores["fit_time"].mean(),
    })

model_comparison = pd.DataFrame(model_rows)

model_comparison.to_csv(
    OUTPUT / "model_comparison.csv",
    index=False
)

print("\nTASK 3 COMPLETED")
print("\nModel Comparison:")
print(
    model_comparison[
        ["model", "cv_f1_mean", "cv_auc_mean",
         "cv_accuracy_mean", "train_accuracy_mean"]
    ].round(4).to_string(index=False)
)

print("\nBest model by CV AUC:")
print(
    model_comparison.loc[
        model_comparison["cv_auc_mean"].idxmax()
    ].to_string()
)


# ==============================
# TASK 4: CLASS IMBALANCE
# ==============================

from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

imbalance_rows = []

# Strategy 1: No balancing
strategies = ["none", "balanced", "smote"]

for strategy in strategies:

    if strategy == "balanced":
        classifier = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )

    else:
        classifier = LogisticRegression(
            max_iter=1000,
            random_state=42
        )

    # Fit imputer and scaler on training data only
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    train_imputed = imputer.fit_transform(X_train)
    test_imputed = imputer.transform(X_test)

    train_scaled = scaler.fit_transform(train_imputed)
    test_scaled = scaler.transform(test_imputed)

    if strategy == "smote":
        smote = SMOTE(random_state=42)
        train_final, y_final = smote.fit_resample(
            train_scaled,
            y_train
        )
    else:
        train_final = train_scaled
        y_final = y_train

    classifier.fit(train_final, y_final)

    predictions = classifier.predict(test_scaled)
    probabilities = classifier.predict_proba(test_scaled)[:, 1]

    imbalance_rows.append({
        "strategy": strategy,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, probabilities),
    })

    if strategy == "smote":
        smote_train_rows = int(len(y_final))
        smote_train_churners = int(y_final.sum())

# Save comparison
imbalance_comparison = pd.DataFrame(imbalance_rows)

imbalance_comparison.to_csv(
    OUTPUT / "imbalance_comparison.csv",
    index=False
)

# Update baseline JSON with SMOTE counts
baseline["smote_train_rows"] = smote_train_rows
baseline["smote_train_churners"] = smote_train_churners

with open(OUTPUT / "split_and_baseline.json", "w") as f:
    json.dump(baseline, f, indent=4)

print("\nTASK 4 COMPLETED")
print("\nImbalance Comparison:")
print(imbalance_comparison.round(4).to_string(index=False))

print("\nSMOTE Training Rows:", smote_train_rows)
print("SMOTE Training Churners:", smote_train_churners)


# ==============================
# TASK 5: THRESHOLD ECONOMICS
# ==============================

from sklearn.metrics import precision_recall_fscore_support

# Train plain Logistic Regression on training split
threshold_model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

threshold_model.fit(X_train, y_train)

test_probabilities = threshold_model.predict_proba(X_test)[:, 1]

threshold_rows = []

thresholds = np.round(np.arange(0.10, 0.701, 0.05), 2)

for threshold in thresholds:

    predictions = (test_probabilities >= threshold).astype(int)

    tp = int(((predictions == 1) & (y_test == 1)).sum())
    fp = int(((predictions == 1) & (y_test == 0)).sum())
    fn = int(((predictions == 0) & (y_test == 1)).sum())

    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    net_value = tp * 0.35 * 4800 - (tp + fp) * 500

    threshold_rows.append({
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "net_value_inr": net_value,
    })

threshold_table = pd.DataFrame(threshold_rows)

threshold_table.to_csv(
    OUTPUT / "threshold_table.csv",
    index=False
)

# Best threshold by net value; tie -> lower threshold
best_net = threshold_table.sort_values(
    ["net_value_inr", "threshold"],
    ascending=[False, True]
).iloc[0]

# Best threshold by F1; tie -> lower threshold
best_f1 = threshold_table.sort_values(
    ["f1", "threshold"],
    ascending=[False, True]
).iloc[0]

chosen_threshold = {
    "threshold": float(best_net["threshold"]),
    "net_value_inr": float(best_net["net_value_inr"]),
    "f1_optimal_threshold": float(best_f1["threshold"]),
    "net_value_at_f1_optimal_inr": float(
        best_f1["net_value_inr"]
    ),
}

with open(OUTPUT / "chosen_threshold.json", "w") as f:
    json.dump(chosen_threshold, f, indent=4)

# Check doubled contact cost
double_cost_values = []

for threshold in thresholds:
    predictions = (test_probabilities >= threshold).astype(int)

    tp = int(((predictions == 1) & (y_test == 1)).sum())
    fp = int(((predictions == 1) & (y_test == 0)).sum())

    net_value = tp * 0.35 * 4800 - (tp + fp) * 1000

    double_cost_values.append({
        "threshold": float(threshold),
        "net_value_inr": net_value,
    })

double_cost_table = pd.DataFrame(double_cost_values)

best_double_cost = double_cost_table.sort_values(
    ["net_value_inr", "threshold"],
    ascending=[False, True]
).iloc[0]

print("\nTASK 5 COMPLETED")
print("\nThreshold Table:")
print(threshold_table.round(3).to_string(index=False))

print("\nChosen Threshold:")
print(json.dumps(chosen_threshold, indent=4))

print("\nBest Threshold with Doubled Contact Cost:")
print(best_double_cost.to_string())


# ==============================
# TASK 6: COEFFICIENTS AND CHURN SCORES
# ==============================

from sklearn.model_selection import cross_val_predict

# 1. Save Logistic Regression coefficients
final_lr = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

final_lr.fit(X_train, y_train)

coefficients = final_lr.named_steps[
    "logisticregression"
].coef_[0]

coefficient_df = pd.DataFrame({
    "feature": X_train.columns,
    "coefficient": coefficients
})

coefficient_df.to_csv(
    OUTPUT / "lr_coefficients.csv",
    index=False
)

# 2. Generate out-of-fold probabilities for all subscribers
oof_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

oof_probabilities = cross_val_predict(
    oof_model,
    X,
    y,
    cv=oof_cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

oof_auc = roc_auc_score(y, oof_probabilities)

# 3. Apply chosen threshold
risk_threshold = chosen_threshold["threshold"]

risk_bands = np.where(
    oof_probabilities >= risk_threshold,
    "High",
    np.where(
        oof_probabilities >= risk_threshold / 2,
        "Medium",
        "Low"
    )
)

# 4. Save subscriber churn scores
churn_scores = pd.DataFrame({
    "subscriber_id": df["subscriber_id"],
    "churn_probability": np.round(oof_probabilities, 4),
    "risk_band": risk_bands
})

churn_scores.to_csv(
    OUTPUT / "churn_scores.csv",
    index=False
)

# 5. Calculate risk band summary
rows_per_band = (
    churn_scores["risk_band"]
    .value_counts()
    .reindex(["High", "Medium", "Low"], fill_value=0)
)

churn_rate_per_band = {}

for band in ["High", "Medium", "Low"]:
    mask = churn_scores["risk_band"] == band
    churn_rate_per_band[band] = float(y[mask].mean())

summary = {
    "oof_roc_auc": float(oof_auc),
    "threshold": float(risk_threshold),
    "rows_per_band": {
        band: int(rows_per_band[band])
        for band in ["High", "Medium", "Low"]
    },
    "churn_rate_per_band": churn_rate_per_band,
}

with open(OUTPUT / "churn_scores_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\nTASK 6 COMPLETED")

print("\nOOF ROC-AUC:", round(oof_auc, 4))
print("\nRisk Band Summary:")
print(json.dumps(summary, indent=4))

print("\nSaved Files:")
print("lr_coefficients.csv")
print("churn_scores.csv")
print("churn_scores_summary.json")
