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

## Part C — Statistical Analysis

### C-1. Hypothesis Testing

All hypothesis tests use a significance level of 0.05.

| Test | Null Hypothesis (H0) | Alternative Hypothesis (H1) | Test Used | Result |
|---|---|---|---|---|
| T1 | Mean resolution time = 24 hours | Mean resolution time is not 24 hours | One-sample t-test | Reject H0 |
| T2 | Weekday and weekend mean resolution times are equal | Their means are different | Independent two-sample t-test | Fail to reject H0 |
| T3 | Mean paired agent difference = 0 | Mean paired agent difference is not 0 | Paired t-test | Reject H0 |
| T4 | All four metro cities have equal mean resolution times | At least one city mean differs | One-way ANOVA | Reject H0 |
| T5 | City and channel are independent | City and channel are associated | Chi-square test | Reject H0 |

**Explanation for the care manager:**

- T1: Average resolution time is significantly different from the 24-hour benchmark.
- T2: We do not have sufficient evidence that weekday and weekend resolution times differ.
- T3: There is a significant difference in agent performance before and after the comparison period.
- T4: Average resolution time varies significantly across the four metro cities.
- T5: The support channel used is associated with the city.

### C-2. Confidence Intervals and Error Rates

The simulation used 2,000 repetitions for each scenario.

| True Mean | Sample Size | Observed Rejection Rate |
|---|---:|---:|
| 24 | 40 | 0.0685 |
| 28 | 40 | 0.2600 |
| 24 | 160 | 0.0555 |
| 28 | 160 | 0.8915 |

**Interpretation:**

- When the true mean is 24, the rejection rate estimates the Type I error rate. It is 6.85% for 40 tickets and 5.55% for 160 tickets.
- When the true mean is 28, the rejection rate estimates statistical power. Power increases from 26.00% to 89.15% when the sample size increases from 40 to 160.
- Increasing the sample size improves the ability to detect a real difference.
- The larger sample requires 120 additional tickets per test, which is three times the original sample size.

### C-3. Chart Communication

**Target audience:** Customer care managers and operations teams.

1. **Average Resolution Hours by City:** The bar chart compares average resolution time across Bengaluru, Delhi, Hyderabad, and Mumbai. It helps managers identify cities with higher average resolution times. A bar chart is suitable for comparing categories.

2. **Distribution of Resolution Hours:** The histogram shows how ticket resolution times are distributed. It helps identify common resolution ranges and unusually long cases. A histogram is suitable for showing the distribution of numerical data.

3. **Subscriber Features Correlation Matrix:** The heatmap displays relationships between numerical subscriber features. It helps identify positive and negative correlations. A heatmap makes correlation patterns easier to compare visually.

### C-4. Outlier Review Policy

The Interquartile Range (IQR) method was used to identify unusually high resolution times.

| IQR Multiplier | Outliers Identified |
|---|---:|
| k = 1.0 | 254 |
| k = 1.5 | 160 |
| k = 3.0 | 34 |

**Recommended policy:** Use k = 1.5 as the primary threshold for manual review. It provides a balanced approach by identifying 160 unusually high values without being as strict as k = 1.0.

- **Strict threshold (k = 1.0):** Flags more cases, increasing manual review workload.
- **Standard threshold (k = 1.5):** Provides a balanced number of cases for investigation.
- **Loose threshold (k = 3.0):** Flags fewer cases but may miss unusual resolution times.

Outliers should be investigated rather than automatically deleted because they may represent genuine customer service problems.


# Part D — Churn Model, Leakage Check and Outreach Threshold

## D-1: Data Leakage

Two leakage features were identified:

1. `retention_offer_declined` — records whether a subscriber declined a retention offer. This information may become available only after a retention intervention, so it should not be used for an earlier churn prediction.
2. `cancellation_reason` — records the reason for cancellation. This is known after cancellation and directly reveals the outcome, making it complete target leakage.

The single-feature AUC values were 0.9233 and 1.0000 respectively.

The clean model achieved a test ROC-AUC of 0.8602, while the model containing leakage features achieved 1.0000.

**Production safeguard:** Maintain a feature-availability audit that checks when each feature becomes available. Reject features recorded after the prediction timestamp and investigate suspiciously high single-feature AUC values.

## D-2: Model Selection

Sixteen machine learning models were evaluated using stratified five-fold cross-validation.

Logistic Regression was selected because it achieved the highest mean CV ROC-AUC of 0.8783 and a mean CV F1-score of 0.5447.

Its mean training accuracy was 0.9024 and mean CV accuracy was 0.8984, showing a small generalization gap.

Two rejected model examples:

- Unlimited Decision Tree (entropy): Training accuracy 1.0000 but CV accuracy 0.8419 and CV AUC 0.6708. This indicates severe overfitting.
- Random Forest (100 trees): Training accuracy 0.9999 but CV accuracy 0.8906 and CV AUC 0.8509. It is more complex and did not outperform Logistic Regression.

**Selected model cost:** Logistic Regression is fast and interpretable, but its linear decision boundary may miss complex nonlinear relationships.

## Business Threshold

The selected outreach threshold was 0.30.

- Maximum estimated net value: INR 27,160.
- F1-optimal threshold: 0.25.
- Net value at F1-optimal threshold: INR 26,700.
- When contact cost doubled to INR 1,000, the best tested threshold became 0.70.

## Churn Risk Segmentation

Out-of-fold ROC-AUC: 0.8727.

| Risk Band | Subscribers | Actual Churn Rate |
|---|---:|---:|
| High | 352 | 56.25% |
| Medium | 260 | 19.23% |
| Low | 1776 | 4.67% |

Risk bands were created using the selected 0.30 threshold:
- High: probability >= 0.30
- Medium: probability >= 0.15 and < 0.30
- Low: probability < 0.15


---

# Part E – Interactive Streamlit Dashboard

## Overview

Developed an interactive dashboard using Streamlit to analyze Airtel customer churn and explore machine learning predictions.

## Dashboard Features

1. **Overview**
   - Total customers
   - Active customers
   - Churned customers
   - Actual churn rate

2. **Customer Analytics**
   - Customer distribution by contract
   - Service type analysis
   - Average monthly charges
   - Customer tenure analysis

3. **Churn Risk Analysis**
   - High-risk customers
   - Medium-risk customers
   - Low-risk customers
   - Predicted churn probabilities

4. **Model Performance**
   - Machine learning model comparison
   - AUC and F1 score analysis
   - Threshold analysis

5. **Customer Explorer**
   - Search customers using Subscriber ID
   - View individual customer information
   - Explore predicted churn probability and risk category

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the dashboard:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## Project Status

Parts A, B, C, D and E developed as part of the Airtel Customer Churn Prediction Capstone Project.
