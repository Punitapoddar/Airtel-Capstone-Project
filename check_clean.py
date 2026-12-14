import pandas as pd

df = pd.read_csv("outputs/rejected_rows.csv")

print("Shape:", df.shape)

print("\nEntity counts:")
print(df["entity"].value_counts())

print("\nReason counts:")
print(df["reason"].value_counts())

print("\nMissing values:")
print(df.isna().sum())

print("\nFirst 10 rows:")
print(df.head(10))