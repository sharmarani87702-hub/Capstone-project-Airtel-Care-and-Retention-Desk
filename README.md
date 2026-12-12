# Part A - Ingest, validate and clean

## How to run
Requires Python 3.12 or newer. Run every command from the project folder, in this order:

1. `pip install -r requirements.txt`
2. `python generate_data.py`
3. `python part_a_ingest.py`
4. `python part_a_clean.py`
5. `python schema_check.py`

## README answers for Part A

**A-1.** The three findings that would distort a churn model most are the duplicates (`exact_duplicate_rows` 30 plus `key_duplicate_rows_after_exact` 20), the tenure problems (`missing_tenure_months` 90 and `tenure_out_of_range` 6) and `billing_total_mismatch` 90. Duplicate subscribers get counted twice and can land in both train and test, which inflates scores. Tenure is usually the strongest churn predictor, so a hole or bad value in it hurts most. A billed total that disagrees with tenure x charges means one of those inputs is wrong.

**A-2.** I used the per-plan median for `monthly_charges_inr`: its MAE was 50.25 INR versus 194.38 (global mean) and 187.15 (global median), so a wrong choice costs roughly 137-144 INR per subscriber. The global median would be better when `plan_id` is unreliable or when a new plan has no history, or if charges barely varied between plans.