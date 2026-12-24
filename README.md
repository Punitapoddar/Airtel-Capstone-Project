### A-1. Three Important Audit Findings

Three audit findings that could distort a churn prediction model are missing tenure values (90 rows), missing monthly charges (60 rows), and billing total mismatches (90 rows). Missing tenure can affect the model's understanding of customer loyalty and how long a subscriber has stayed with Airtel. Missing monthly charges can create inaccurate pricing patterns, while billing mismatches can introduce misleading financial information. These data quality issues may reduce the accuracy and reliability of churn predictions if they are not handled properly.

### A-2. Imputation Trade-off

I used the plan-wise median to impute missing monthly charges because it produced the lowest Mean Absolute Error (MAE) of ₹50.25. In comparison, global median produced an MAE of ₹187.15 and global mean produced an MAE of ₹194.38. Choosing global median instead of plan-wise median would cost approximately ₹136.90 more per subscriber in prediction error. Global median could be a better choice when plan-wise data is too limited or unreliable to calculate a representative median.

## How to Run


**1. Install required libraries**

```bash
pip install -r requirements.txt
```

**2. Generate project data**

```bash
python generate_data.py
```

**3. Run schema validation**

```bash
python schema_check.py
```

**4. Run data ingestion and cleaning**

```bash
python part_a_clean.py
```

**5. Run imputation experiment**

```bash
python part_a_imputation.py
```

The output files are saved in the `data/clean/` and `outputs/` folders.
## B-1. Engine Comparison and Trade-offs

For analytical queries on a large dataset of 100 million rows, I would prefer **DuckDB** because it is designed for analytical workloads and uses columnar processing, which can provide efficient query execution on large datasets.

In my project, the measured execution times were:

| Query | SQLite (seconds) | Pandas (seconds) | DuckDB (seconds) |
|---|---:|---:|---:|
| q07 | 0.007302 | 0.007195 | 0.008464 |
| q08 | 0.034241 | 0.329626 | 0.021307 |

These measurements were taken on a small dataset, so they cannot directly predict performance on 100 million rows. However, they show that DuckDB performed better than Pandas for q08 in my experiment.

In q05, UNION ALL returned 1,501 rows, whereas UNION returned 1,261 rows. The difference is 240 duplicate rows.

- **UNION ALL** keeps duplicate records and is useful when every record must be preserved.
- **UNION** removes duplicate records and is useful when only unique results are required.

## B-2. Database Constraints and Their Importance

I tested five invalid database insertions to verify that the database constraints work correctly.

1. **Foreign Key Constraint (fk_unknown_plan):** Prevents inserting a subscriber with a plan ID that does not exist. Without this constraint, subscribers could be linked to invalid plans.

2. **Primary Key Constraint (pk_duplicate):** Prevents inserting a duplicate subscriber ID, such as S0001. Without it, the same subscriber could have multiple conflicting records.

3. **Unique Phone Constraint (unique_phone):** Prevents two subscribers from having the same phone number. Without it, duplicate phone numbers could create communication and identification problems.

4. **NOT NULL Constraint (not_null_name):** Prevents inserting a subscriber without a name. Without it, important customer information would be missing.

5. **Foreign Key Constraint (fk_unknown_subscriber):** Prevents inserting a ticket for a subscriber ID that does not exist, such as S9999. Without it, tickets could become orphan records and could not be linked to a valid subscriber.

All five invalid insertions raised database integrity errors, confirming that the constraints were working correctly.