# Decision log

All design, data cleaning, modelling, threshold, and explainability decisions for the Code Klyro simulated learner dropout risk model are recorded below in chronological order. Model selection, hyperparameter choices, decision threshold, and risk band cut-offs were locked before scoring the held-out test snapshot.

## 2026-12-12: Dropout window definition

Decision: Use 21 consecutive calendar days without learner activity while the pathway remains incomplete as the primary dropout definition.

Rationale: The 21-day threshold aligns with the platform specification and balances early mentor intervention against false alarms from normal self-paced study breaks. Rebuilding the rule from deduplicated activity at 1 November 2026 matched the supplied dropout indicator on 99.76 percent of enrolments (54,732 of 54,864), isolating 132 slowed active learners with 22 to 38 day gaps. Sensitivity checks at 14 days and 30 days are evaluated in the appendix.

## 2026-12-12: Prediction design and snapshot schedule

Decision: Formulate dropout prediction as a snapshot-based early-warning task evaluated out-of-time.

Snapshots selected:
- Pooled training snapshots: 29 August 2026 (20,884 eligible enrolments, 12.41 percent positive) and 19 September 2026 (25,972 eligible enrolments, 12.74 percent positive), totalling 46,856 rows across 30,397 unique learners (12.59 percent positive). The snapshot date is kept as metadata only and never passed as a feature.
- Held-out test snapshot: 10 October 2026 (25,114 eligible enrolments, 12.36 percent positive). Its 21-day forward label window ends on 31 October 2026, strictly inside the 1 November 2026 data snapshot.
- Latest scoring snapshot for the local dashboard: 1 November 2026 (21,589 eligible active enrolments, unlabelled).

Rationale: An out-of-time test snapshot mirrors real operational scoring where a model trained on past cohorts predicts future disengagement for currently active learners.

## 2026-12-12: Snapshot eligibility and forward label rules

Decision: At prediction date S, include enrolments enrolled on or before S, not completed on or before S, and with days since last activity (or since enrolment if no activity yet) at most 21 days. Assign label 1 if zero activity occurs in the 21 days strictly after S (S exclusive to S plus 21 days inclusive) and the enrolment is not completed by S plus 21 days; otherwise assign 0.

Rationale: Excluding learners already inactive for more than 21 days prevents scoring learners who have already met the dropout definition and focuses mentor capacity on active learners who can still be retained.

## 2026-12-12: Excluded leakage fields and privacy rules

Decision: Exclude the following fields from all modelling features:
- Enrolment outcome fields: dropout_flag, status, completion_date, last_activity_date.
- Module progress snapshot status: Module_Progress status (because abandoned appears exclusively on dropped enrolments); derive progress strictly from started_at and completed_at timestamps cut on or before S, and aggregate completed module time and attempts only across modules completed on or before S.
- Project review fields: review_status and rubric_score (no review timestamp exists, so reviews may post-date S); use only submission counts and submission timing on or before S.
- Mentor snapshot caseload: Mentors active_learners (current snapshot count).
- Direct personal identifiers: full_name, email, and mentor_name dropped during cleaning.

Rationale: Prevents target leakage and ensures all downstream tables, reports, and dashboard outputs contain pseudonymised identifiers only.

## 2026-12-12: Data cleaning and event-to-enrolment routing rules

Decision: Clean all 12 modelling tables independently from raw simulated JSON exports and log every step in docs/data_quality_log.csv:
- Remove 10,914 exact duplicate activity rows (identical apart from activity_id), leaving 1,819,739 unique rows.
- Standardise inconsistent labels across learner_type (457 rows), acquisition_channel (18 variants mapped to 7 standard channels across 7,927 rows), country (code and lowercase variants across 2,080 rows), and activity_type (14,748 rows trimmed and lowercased).
- Preserve literal string None in prior_experience (19,771 learners) as a valid category separate from 2,115 true nulls (4.00 percent).
- Retain missing values in country (3.03 percent), prior_experience (4.00 percent), weekly_hours_goal (1.99 percent), activity duration (0.98 percent), and mentorship rating (59.88 percent) for imputation inside training folds only (with a missing-rating indicator for mentorship).
- Never merge or deduplicate learners by email (6,839 distinct email addresses are shared across 19,836 learners).
- Retain 3,928 enrolments that never started and retain 2,371 learners assigned a mentor with zero sessions while pairing the mentor flag with session-based features.
- Route Learner_Activity, Assessments, and Projects to enrollment_id via module_id to Modules pathway_id and (learner_id, pathway_id), achieving zero unmapped rows. Attach Mentorship_Sessions (which have no module key) to every enrolment of that learner active on the session date.

## 2026-12-12: Outlier capping policy

Decision: Cap Learner_Activity duration_minutes at the 99th percentile (95.0 minutes, affecting 17,736 rows; raw maximum 720.0 minutes) and Module_Progress time_spent_minutes at the 99th percentile (589.0 minutes, affecting 2,510 rows; raw maximum 7,476.0 minutes). Delete zero rows.

Rationale: Extreme idle-tab durations distort window sums and tree split points while the underlying events still represent genuine learner activity. Capping at the 99th percentile limits outlier leverage without discarding valid engagement records.

## 2026-12-12: Model family selection and imbalance handling (locked before test evaluation)

Decision: Select Tuned LightGBM (unweighted) with 52 engineered features inside a scikit-learn preprocessing pipeline (median numeric imputation; constant Missing category imputation plus one-hot encoding for categoricals).

Grouped 5-fold cross-validation results (StratifiedGroupKFold grouped by learner_id on 46,856 pooled training rows, zero learner overlap across folds):
- Majority class baseline: PR-AUC 0.1259, ROC-AUC 0.5000, Brier 0.1259, Top-10% precision 0.0915.
- One-feature recency rule (days since last activity): PR-AUC 0.3992 (+/- 0.0107), ROC-AUC 0.7542, Brier 0.1876, Top-10% precision 0.4723.
- Logistic regression (scaled, balanced): PR-AUC 0.6214 (+/- 0.0175), ROC-AUC 0.8431, Brier 0.1441, Top-10% precision 0.6618.
- Random forest (balanced): PR-AUC 0.7572 (+/- 0.0094), ROC-AUC 0.9138, Brier 0.0976, Top-10% precision 0.7689.
- Histogram gradient boosting (balanced): PR-AUC 0.8084 (+/- 0.0111), ROC-AUC 0.9330, Brier 0.0811, Top-10% precision 0.8212.
- LightGBM (default, balanced): PR-AUC 0.8162 (+/- 0.0094), ROC-AUC 0.9355, Brier 0.0737, Top-10% precision 0.8310.

Hyperparameter search space (18 draws via RandomizedSearchCV optimising average precision): n_estimators in [200, 300, 450, 600], learning_rate in [0.02, 0.03, 0.05, 0.08], num_leaves in [15, 31, 47, 63], min_child_samples in [20, 40, 60, 100], subsample in [0.7, 0.8, 0.9, 1.0], colsample_bytree in [0.6, 0.75, 0.9, 1.0], reg_alpha in [0.0, 0.5, 2.0, 5.0], reg_lambda in [0.0, 1.0, 5.0, 10.0].

Selected hyperparameters: n_estimators 300, learning_rate 0.08, num_leaves 47, min_child_samples 100, subsample 1.0, colsample_bytree 0.6, reg_alpha 5.0, reg_lambda 0.0.

Imbalance comparison on identical 5-fold grouped splits:
- Tuned LightGBM (balanced weights): CV PR-AUC 0.8193 (+/- 0.0086), ROC-AUC 0.9365, Brier 0.0647, Top-10% precision 0.8318, OOF F2 0.7463 at threshold 0.4050.
- Tuned LightGBM (unweighted): CV PR-AUC 0.8214 (+/- 0.0076), ROC-AUC 0.9372, Brier 0.0457, Top-10% precision 0.8350, OOF F2 0.7444 at threshold 0.1300.

Rationale: LightGBM installed cleanly on Python 3.14.7 and outperformed all other candidate families on PR-AUC, ROC-AUC, and Top-10% precision. Unweighted training was chosen over balanced class weights because it achieved slightly higher CV PR-AUC (0.8214 vs 0.8193), higher ROC-AUC (0.9372 vs 0.9365), higher Top-10% precision (0.8350 vs 0.8318), and substantially better probability calibration (Brier score 0.0457 vs 0.0647), allowing predicted probabilities in the dashboard to reflect genuine empirical dropout risk while recall is controlled directly through the decision threshold.

## 2026-12-12: Decision threshold and risk band cut-offs (locked before test evaluation)

Decision:
- Decision threshold: 0.1300, selected by maximising the F2 score (0.7444, favouring recall over precision with beta equal to 2) across 5-fold out-of-fold training predictions (OOF recall 0.8161, OOF precision 0.5507).
- High risk band: predicted probability at least 0.3822 (90th percentile of out-of-fold training predictions, isolating roughly the top 10 percent highest-risk enrolments for urgent mentor outreach).
- Medium risk band: predicted probability from 0.1300 up to 0.3822 (flagged above the F2 decision threshold for standard check-in).
- Low risk band: predicted probability below 0.1300 (below the alert threshold).

Rationale: Selecting cut-offs strictly on out-of-fold training predictions avoids test leakage while giving mentors a clear, capacity-aligned three-tier triage queue.

## 2026-12-12: Learner-level explanation method

Decision: Use exact TreeSHAP via the shap library (version 0.54.1, which installed cleanly on Python 3.14.7), summing one-hot encoded categorical contributions back to their parent feature among the 52 modelling features.

Rationale: TreeSHAP provides exact, additive, per-learner risk driver attributions consistent with the production LightGBM model and fast enough for interactive inspection in the local Streamlit dashboard as well as batch export on the held-out test set.

## 2026-12-12: Dropout window sensitivity appendix design

Decision: Evaluate 14-day and 30-day inactivity windows alongside the main 21-day definition using non-overlapping historical snapshots whose forward test windows all end on 31 October 2026, strictly inside the 1 November 2026 simulated export.

Snapshots and configuration:
- 14-day window: training snapshots 19 September 2026 and 3 October 2026; held-out test snapshot 17 October 2026.
- 21-day main window: training snapshots 29 August 2026 and 19 September 2026; held-out test snapshot 10 October 2026.
- 30-day window: training snapshots 2 August 2026 and 1 September 2026; held-out test snapshot 1 October 2026.
- Modelling setup: reuse the locked unweighted LightGBM hyperparameters from the 21-day model, fit on each window's pooled training snapshots, and pick each window's decision threshold independently by maximising F2 score on 5-fold learner-grouped out-of-fold training predictions.

Rationale: Keeping every test window inside the observed data avoids right-censoring bias, while fixing the model architecture and deriving each threshold from out-of-fold training scores provides a fair comparison of window trade-offs.

## 2026-12-12: 1 November 2026 scoring snapshot caveat

Decision: Retain the locked training risk band cut-offs when scoring the 1 November 2026 snapshot, flag the right-edge activity drop via PSI monitoring, and instruct dashboard users to prioritise learners by relative ranking rather than raw High band counts.

Rationale: In the simulated export, new enrolments stop after 25 October and daily activity thins out sharply from 14,222 events on 26 October to 2,148 on 31 October and 8 partial-day events on 1 November. This export boundary taper makes active learners appear artificially stale, raising predicted probability PSI to 1.6984 and inflating the High risk band share to 38.99 percent (8,417 enrolments). The relative risk ordering remains informative for mentor outreach while absolute band volumes reflect the end-of-export taper.
