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

## README answers for Part C

**C-1.**
- **T1 (one-sample t).** H0: mean resolution time is 24 h; H1: it is not 24 h. One group is compared with a fixed promised value, so a one-sample t test fits. Reject H0 (t = 7.30, p < 0.001): tickets take longer than the promised 24 hours, about 26 hours on average.
- **T2 (two-sample t).** H0: weekday and weekend tickets have the same mean time; H1: they differ. The two groups contain different tickets, so they are independent, not paired. Fail to reject H0 (t = -1.34, p between 0.10 and 0.30): we cannot say that weekend tickets are handled differently.
- **T3 (paired t).** H0: the mean of hours_before - hours_after is 0; H1: it is not 0. The same 30 agents are measured twice, so the differences are paired. Reject H0 (t = 4.82, df 29): the agents' working hours changed between the two periods.
- **T4 (one-way ANOVA).** H0: the four metro cities have equal mean resolution time; H1: at least one city differs. More than two groups are compared on a mean, and repeated t tests would inflate the false-alarm rate. Reject H0 (F = 12.38, p < 1e-6): at least one city is slower, and the confidence intervals point to Hyderabad (28.19 to 32.06 h).
- **T5 (chi-square test of independence).** H0: the channel mix does not depend on city; H1: it does. Both variables are categories in a count table, so a test of means does not apply. Reject H0 (chi-square 42.39, df 6): customers in different cities use app, call and store in different proportions.

**C-2.** With the true mean equal to 24 (H0 true) the Type I error rate was 0.0685 at 40 tickets and 0.0555 at 160, both close to the 5% we set. The power at a true mean of 28 hours was 0.26 at 40 tickets (a 4-hour slowdown is missed about 74% of the time) and 0.8915 at 160 tickets. Moving from 40 to 160 tickets per study costs 120 more tickets to review (4 times the effort) and raises the chance of detecting the slowdown from about 1 in 4 to about 9 in 10.

**C-3.**
- **City bar chart.** Audience: the regional operations head. Message: Hyderabad is the slowest metro at about 30 h on average against about 23.5 h in Bengaluru (use the numbers in your chart title). A bar chart compares one number across four categories, and the axis starts at 0 so the bar lengths are honest.
- **Resolution histogram.** Audience: the care manager who owns the 24-hour promise. Message: the median ticket closes in 21.9 h, but the mean is 26.07 h because a long right tail (skew 2.06) of slow tickets pulls it up. A histogram shows the shape of one continuous variable, which a single average hides.
- **Correlation heatmap.** Audience: the retention data team. Message: churn is most correlated with the feature named in the chart title (its r is in the title). A heatmap shows many pairwise relationships at once, so redundant and suspicious features are easy to spot.

**C-4.** I would use the IQR rule at 1.5: it sends 160 tickets (about 4.6% of 3,492) to manual review, a workload a team can handle. The stricter rule (IQR 3.0) sends only 34 and would miss 126 tickets that the 1.5 rule catches. The looser rule (IQR 1.0) sends 254, 94 more reviews, mostly tickets that are only moderately slow. The z-score rule (64 tickets) assumes bell-shaped data; ours is strongly right-skewed (skew 2.06) and the outliers themselves inflate the standard deviation, so it misses slow tickets.

## README answers for Part D

**D-1.** The leaks are cancellation_reason (single-feature AUC 1.000) and retention_offer_declined (0.923). cancellation_reason is filled in only after a subscriber has cancelled, so it records the outcome itself. retention_offer_declined is recorded when the retention team calls a customer who is already leaving. Neither is known at the moment we predict. With them the test AUC is about 1.000 against about 0.86 for the clean model. A check in production: store the time each feature becomes available and reject any feature stamped after the prediction time, and run the single-feature AUC scan on every training run, flagging 0.90 or more.

**D-2.** I would ship the logistic regression: the highest cross-validated AUC (0.878) and F1 (0.545), and its train accuracy (0.902) is close to its cross-validated behaviour, so it does not overfit. I rejected dt_entropy (cv AUC 0.671 with train accuracy 1.000: it memorises the training rows) and rf_100 (train accuracy 1.000 but cv AUC only 0.851, below lr). gb_lr0.1 (0.870) lies inside lr's two-standard-deviation range, so it adds no measured gain. The cost of my pick: it cannot capture interactions between features unless I add them, so it may miss non-linear patterns; in return it is fast, stable and its coefficients can be read by the business.

**D-3.** I would ship class_weight="balanced": recall 0.758 against 0.348 without correction and 0.742 with SMOTE, F1 0.500, and it needs no synthetic rows. The cost: accuracy falls from 0.885 to 0.791 and precision is only 0.373, so about 63% of the people we call would not have churned, and each of those calls costs INR 500.

**D-4.** The F1-optimal threshold is 0.25 and the net-value threshold is 0.30. On the 478 test subscribers, choosing 0.25 earns about INR 26,700 against about INR 27,160 at 0.30, a loss of about INR 460, because the curve is flat there. If the contact cost doubled to INR 1,000, the best threshold moves to the top of the tested grid, 0.70 (INR 8,880): each call is more expensive, so only very likely churners are worth calling. The grid stops at 0.70, so the true best could be higher.

**D-5.** (1) tenure_months (-0.43), contract_one-year (-0.43), contract_two-year (-0.56) and autopay (-0.41) are negative, so offering a one- or two-year contract with a discount and moving subscribers to autopay should lower churn. (2) usage_change_pct has the strongest coefficient (-0.94), so a fall in usage should trigger a retention call, and tickets_90d (+0.61) says to follow up proactively after repeated tickets. The coefficients show association, not cause: they do not prove that a contract offer or an autopay discount will itself reduce churn, and they are on standardised features, so they compare strength, not rupees.

Part E was not completed.