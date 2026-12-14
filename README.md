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
# Airtel-Capstone-Project
Airtel Data Analytics Capstone Project
