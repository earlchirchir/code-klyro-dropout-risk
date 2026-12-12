# Model card: Code Klyro learner dropout risk model

## 1. Model purpose and intended use

This supervised classification model estimates the probability that an active learner enrolment on the Code Klyro platform will drop out during the next 21 days.

Intended use: Prioritising proactive mentor check-ins and human support outreach for active learners ranked by estimated dropout probability and risk band.

Out-of-scope uses: Automated account suspension, automated messaging without mentor review, grading or certification decisions, or deployment on real learner records without re-validation on production data.

## 2. Data source

All data used to develop, validate, and score this model is simulated EdTech platform data exported at a 1 November 2026 (UTC) snapshot (2,479,725 total records across 17 JSON tables). Twelve learner-level and reference tables feed the modelling pipeline, anchored at the enrolment grain (54,864 enrolments across 52,843 learners). Direct personal identifiers (names and email addresses) were dropped during cleaning so all features, reports, and dashboard outputs use pseudonymised identifiers only.

## 3. Target definition and snapshot design

- Eligibility at prediction date S: Enrolled on or before S, not completed on or before S, and inactive for 21 or fewer calendar days at S.
- Forward label at S: 1 if zero deduplicated activity occurs during the 21 calendar days strictly after S and the enrolment is not completed by S plus 21 days; 0 otherwise.
- Pooled training snapshots: 29 August 2026 (20,884 eligible enrolments, 12.41 percent positive) and 19 September 2026 (25,972 eligible enrolments, 12.74 percent positive), totalling 46,856 rows across 30,397 unique learners (12.59 percent positive).
- Held-out out-of-time test snapshot: 10 October 2026 (25,114 eligible enrolments across 24,764 unique learners, 3,105 positives, 12.36 percent positive). Forward test labels agreed with the supplied dropout flag on 99.47 percent of test enrolments.
- Latest scoring snapshot: 1 November 2026 (21,589 eligible active enrolments across 21,318 learners, unlabelled).

## 4. Features and leakage safeguards

Fifty-two features (46 numeric, 6 categorical) are generated per enrolment strictly from records dated on or before snapshot date S across seven domains: tenure, activity recency and frequency (7, 14, and 28-day windows plus activity type shares), module progress dates and completed-module effort, assessment scores and retakes, project submission timing, mentorship session history, and learner or programme context.

Leakage fields excluded from modelling: enrolment status, supplied dropout flag, completion date, last activity date, module progress status, project review status, project rubric score, current mentor active learner caseload, snapshot date, and any event timestamp after S.

## 5. Model architecture and selection

The selected model is a scikit-learn pipeline combining training-only preprocessing (median numeric imputation, constant Missing imputation and one-hot encoding for categoricals) with an unweighted LightGBM classifier (300 trees, learning rate 0.08, 47 leaves, minimum 100 samples per leaf, 0.60 column subsampling, L1 regularisation 5.0, random seed 42).

Selection was performed exclusively via 5-fold learner-grouped cross-validation (StratifiedGroupKFold on learner identifier, zero learner overlap across folds), where tuned unweighted LightGBM outperformed the majority baseline (PR-AUC 0.1259), one-feature recency rule (0.3992), logistic regression (0.6214), random forest (0.7572), histogram gradient boosting (0.8084), default balanced LightGBM (0.8162), and tuned balanced LightGBM (0.8193, Brier 0.0647), reaching CV PR-AUC 0.8214 (+/- 0.0076), ROC-AUC 0.9372, and Brier score 0.0457.

## 6. Held-out test evaluation (10 October 2026, n = 25,114)

| Metric | Held-out test value |
| --- | --- |
| Decision threshold (locked from OOF max F2) | 0.1300 |
| ROC-AUC | 0.9444 |
| PR-AUC (average precision) | 0.8248 |
| Brier score | 0.0447 |
| Accuracy | 0.8962 |
| Precision | 0.5548 |
| Recall | 0.8122 |
| F1 score | 0.6593 |
| F2 score | 0.7433 |
| Top-10% precision | 0.8296 |
| Top-10% recall | 0.6712 |
| Top-20% precision | 0.5132 |
| Top-20% recall | 0.8303 |
| Confusion matrix (TN / FP / FN / TP) | 19,985 / 2,024 / 583 / 2,522 |

## 7. Decision threshold and risk bands

Cut-offs were locked from 5-fold out-of-fold training predictions before scoring the test set:

| Risk band | Probability rule | Test enrolments | Share of cohort | Observed dropouts | Observed dropout rate | Mean predicted probability | Share of all dropouts captured |
| --- | --- | --- | --- | --- | --- | --- | --- |
| High | >= 0.3822 | 2,474 | 9.85% | 2,077 | 83.95% | 81.35% | 66.89% |
| Medium | 0.1300 to 0.3822 | 2,072 | 8.25% | 445 | 21.48% | 21.43% | 14.33% |
| Low | < 0.1300 | 20,568 | 81.90% | 583 | 2.83% | 2.78% | 18.78% |

## 8. Explainability

Global importance is measured via held-out test permutation importance on average precision. The top five predictors are days in current module (0.2471), days since last assessment (0.1478), days since last activity (0.0858), assessment retakes (0.0841), and days since last project submission (0.0618). Per-learner risk drivers are computed via exact TreeSHAP values aggregated back to the 52 original modelling features.

## 9. Fairness and subgroup evaluation (held-out test snapshot)

| Subgroup | Enrolments | Base rate | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Top-10% precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Professional | 10,984 | 12.85% | 0.8875 | 0.5413 | 0.8129 | 0.6499 | 0.9418 | 0.8248 | 0.8535 |
| Student | 8,920 | 13.69% | 0.8882 | 0.5627 | 0.8231 | 0.6684 | 0.9461 | 0.8325 | 0.8711 |
| Organizational | 5,210 | 9.08% | 0.9282 | 0.5772 | 0.7822 | 0.6643 | 0.9438 | 0.8058 | 0.6756 |
| Data Analyst | 10,833 | 11.81% | 0.8970 | 0.5431 | 0.8022 | 0.6477 | 0.9424 | 0.8150 | 0.7998 |
| Web Developer | 9,667 | 11.99% | 0.8937 | 0.5379 | 0.8024 | 0.6440 | 0.9375 | 0.8115 | 0.8087 |
| Python Foundations | 4,614 | 14.46% | 0.8997 | 0.6099 | 0.8486 | 0.7097 | 0.9597 | 0.8667 | 0.9134 |

Discrimination is highly consistent across learner types (ROC-AUC 0.9418 to 0.9461) and pathways (ROC-AUC 0.9375 to 0.9597). Organisational learners show slightly lower recall (0.7822) and top-10% precision (0.6756) than students and professionals because their base dropout rate is lower (9.08 percent versus 12.85 to 13.69 percent).

## 10. Limitations and operational caveats

- Simulated data: All patterns reflect simulated learner behaviour; retraining and recalibration are mandatory before any production deployment on real learners.
- Export boundary taper on 1 November 2026: In the simulated export, new enrolments cease after 25 October and daily activity tapers from 14,222 events on 26 October to 2,148 on 31 October and 8 on 1 November. Consequently, Population Stability Index flags substantial recency shift on 1 November (score PSI 1.6984), pushing 38.99 percent of active enrolments into the High risk band. Relative ranking remains useful for triage, while absolute band volumes on boundary-truncated exports should always be reviewed alongside PSI checks.
- Observational associations: SHAP drivers explain predictive risk signals rather than causal intervention effects.
- Window sensitivity: Shifting from 21 days to 14 days drops held-out PR-AUC to 0.6421 because 19.94 percent of 14-day inactive learners return within days 15 to 21. Extending to 30 days raises PR-AUC to 0.9160 but delays intervention by 9 days.
