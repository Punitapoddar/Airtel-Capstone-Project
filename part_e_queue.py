
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
DATA = ROOT / "data" / "clean"

# Load files
tickets = pd.read_csv(DATA / "tickets.csv")
extractions = pd.read_csv(OUTPUT / "extraction_results.csv")
scores = pd.read_csv(OUTPUT / "churn_scores.csv")
subscribers = pd.read_csv(DATA / "subscribers.csv")

# Keep only accepted extractions
extractions = extractions[
    extractions["status"] == "accepted"
].copy()

# Join ticket and extraction data
df = tickets.merge(
    extractions[["ticket_id", "urgency", "issue_type"]],
    on="ticket_id",
    how="inner"
)

# Join churn risk data
df = df.merge(
    scores,
    on="subscriber_id",
    how="left"
)

# Remove rows without risk scores
df = df.dropna(subset=["risk_band", "churn_probability"])

# Sorting priorities
urgency_order = {
    "urgent": 0,
    "normal": 1,
    "low": 2
}

risk_order = {
    "High": 0,
    "Medium": 1,
    "Low": 2
}

df["urgency_rank"] = df["urgency"].map(urgency_order)
df["risk_rank"] = df["risk_band"].map(risk_order)

# Urgency-only queue
urgency_queue = df.sort_values(
    ["urgency_rank", "created_at", "ticket_id"]
).head(25).copy()

# Risk-aware queue
risk_queue = df.sort_values(
    ["urgency_rank", "risk_rank", "created_at", "ticket_id"]
).head(25).copy()

columns = [
    "ticket_id",
    "subscriber_id",
    "urgency",
    "issue_type",
    "risk_band",
    "churn_probability"
]

# Save risk-aware priority queue
risk_queue[columns].to_csv(
    OUTPUT / "priority_queue.csv",
    index=False
)

# Evaluation using actual churn labels
base_churn_rate = subscribers["churned"].mean()

actual_labels = subscribers[["subscriber_id", "churned"]]

urgency_eval = urgency_queue.merge(
    actual_labels,
    on="subscriber_id",
    how="left"
).drop_duplicates("subscriber_id")

risk_eval = risk_queue.merge(
    actual_labels,
    on="subscriber_id",
    how="left"
).drop_duplicates("subscriber_id")

urgency_subscribers = urgency_eval["subscriber_id"].nunique()
risk_subscribers = risk_eval["subscriber_id"].nunique()

urgency_churn_rate = urgency_eval["churned"].mean()
risk_churn_rate = risk_eval["churned"].mean()

low_band_count = (
    urgency_queue["risk_band"] == "Low"
).sum()

evaluation = {
    "base_churn_rate": round(float(base_churn_rate), 4),
    "urgency_only_distinct_subscribers": int(urgency_subscribers),
    "urgency_only_churn_rate": round(float(urgency_churn_rate), 4),
    "risk_aware_distinct_subscribers": int(risk_subscribers),
    "risk_aware_churn_rate": round(float(risk_churn_rate), 4),
    "risk_aware_lift": round(
        float(risk_churn_rate / base_churn_rate), 2
    ) if base_churn_rate else None,
    "urgency_only_low_band_tickets": int(low_band_count)
}

with open(OUTPUT / "queue_evaluation.json", "w") as f:
    json.dump(evaluation, f, indent=4)
print("\nPriority queue:")
print(risk_queue[columns].to_string(index=False))

print("\nQueue evaluation:")
print(json.dumps(evaluation, indent=4))
