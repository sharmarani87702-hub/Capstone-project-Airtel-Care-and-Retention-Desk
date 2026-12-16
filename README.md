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

## README answers for Part B

**B-1. Trade-off.** For a nightly job on 100 million rows I would use DuckDB for q07 and q08. It is a columnar, vectorised engine that runs window functions in parallel and can spill to disk, so it handles ranking and moving averages over a large table in one SQL statement. SQLite is a single-threaded row store built for transactions, and pandas needs the whole table in memory (100 million rows would take many gigabytes and the rolling/rank steps copy data). On our small table the measured seconds were q07: SQLite <s>, pandas <s>, DuckDB <s>; q08: SQLite <s>, pandas <s>, DuckDB <s>. These are tiny numbers on 2,388 rows, so they show only that all three engines agree, not how they scale. In q05, UNION ALL gives 1,501 and UNION gives 1,261: the difference of 240 is the subscribers who raised both a billing and a router ticket (they appear in both lists, UNION ALL counts them twice, UNION and INTERSECT count them once). UNION is right when I want distinct subscribers (how many customers contacted us); UNION ALL is right when I want the total number of rows or the sides cannot overlap, and it is faster because it skips the de-duplication.

**B-2. What each constraint prevented.**
- fk_unknown_plan: a subscriber pointing to a plan that does not exist (for example P99); without it, joins to plans would silently drop that subscriber from q02 and q09 and the plan revenue and churn numbers would be wrong.
- pk_duplicate: a second subscriber S0001; without it the same customer is counted twice, which distorts churn rates and can leak the same person into both the train and test split in Part D.
- unique_phone: two subscribers sharing one phone; without it identities get mixed up and the wrong customer is contacted or merged.
- not_null_name: a subscriber without a name; without it outreach lists and name filters such as the q01 LIKE 'A%' silently miss or break on that row.
- fk_unknown_subscriber: a ticket for a subscriber that does not exist (S9999); without it orphan tickets inflate tickets_90d and the ticket totals, and no customer can be tied to them.

## How to run
Requires Python 3.12 or newer. Run every command from the project folder, in this order:

1. `pip install -r requirements.txt`
2. `python generate_data.py`
3. `python part_a_ingest.py`
4. `python part_a_clean.py`
5. `python schema_check.py`
6. `python build_db.py`
7. `python run_queries.py`
8. `python part_b_reconcile.py`