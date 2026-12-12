# Numbers to know

All figures below come from the simulated Code Klyro dataset (snapshot date 1 November 2026, UTC) and the executed modelling pipeline.

## 1. Raw and cleaned dataset counts

- Total raw tables: 17 JSON files (12 modelling tables, 5 organisation project management tables exported to CSV only)
- Total raw records across all 17 tables: 2,479,725
- Learners: 52,843 rows
- Enrollments (modelling grain): 54,864 rows (2,021 learners hold two enrolments in distinct pathways)
- Learner activity raw rows: 1,830,653
- Exact duplicate activity rows removed: 10,914
- Learner activity cleaned rows: 1,819,739
- Module progress: 251,656 rows
- Assessments: 148,740 rows
- Projects: 47,982 rows
- Mentorship sessions: 88,704 rows
- Pathways: 3 rows (Data Analyst, Web Developer, Python Foundations)
- Modules: 22 rows (8 Data Analyst, 8 Web Developer, 6 Python Foundations)
- Cohorts: 129 rows
- Organizations: 110 rows
- Mentors: 100 rows
- Export-only organisation tables: Onboarding tasks 1,650, Stakeholders 445, Stakeholder concerns 538, Communication plan 840, Risk register 446
- Orphan foreign keys across all 17 checks: 0
- Unmapped rows when routing activity, assessments, and projects to enrolments: 0

## 2. Data quality and cleaning counts

- Shared email addresses (case-insensitive): 6,839 distinct emails shared across 19,836 learners (full names and emails dropped)
- Learner type labels standardised: 457 rows
- Acquisition channel labels standardised (18 variants to 7 channels): 7,927 rows
- Country labels standardised: 2,080 rows (1,599 nulls retained, 3.03 percent)
- Prior experience literal None preserved: 19,771 rows; true nulls retained: 2,115 rows (4.00 percent)
- Weekly hours goal nulls retained: 1,053 rows (1.99 percent)
- Activity type labels standardised: 14,748 rows
- Activity duration nulls retained: 17,904 rows (0.98 percent)
- Activity duration capped at 99th percentile (95.0 minutes; raw max 720.0): 17,736 rows
- Module time spent capped at 99th percentile (589.0 minutes; raw max 7,476.0): 2,510 rows
- Mentorship rating nulls retained: 53,115 rows (59.88 percent)
- Learners with assigned mentor true and zero mentorship sessions: 2,371
- Enrolments that never started (zero activity and zero module progress, retained): 3,928 (7.16 percent)

## 3. Enrolment status, label agreement, and exploratory findings at 1 November 2026

- Active enrolments: 21,721 (39.59 percent)
- Dropped enrolments: 19,125 (34.86 percent)
- Completed enrolments: 14,018 (25.55 percent)
- Agreement between rebuilt 21-day rule and supplied dropout flag: 99.76 percent (54,732 of 54,864)
- Disagreements: 132 active enrolments with inactivity gaps of 22 to 38 days (median 23.0 days)

### Rebuilt 21-day dropout rates by segment (all 54,864 enrolments)

- By pathway: Data Analyst 35.59 percent (n = 22,142), Web Developer 37.51 percent (n = 18,908), Python Foundations 31.00 percent (n = 13,814)
- By learner type: Professional 37.39 percent (n = 24,259), Student 38.91 percent (n = 19,762), Organizational 23.04 percent (n = 10,843)
- By acquisition channel: Organization invite 23.02 percent (n = 8,960), Admin bulk upload 23.10 percent (n = 1,883), Referral 37.23 percent (n = 8,907), Newsletter 37.38 percent (n = 4,435), Organic search 37.04 percent (n = 10,853), Paid ads 37.09 percent (n = 8,838), Social media 40.84 percent (n = 10,988)
- By enrolment month: 2026-03 33.49 percent (n = 866), 2026-04 44.40 percent (n = 4,534), 2026-05 45.92 percent (n = 11,249), 2026-06 43.03 percent (n = 5,082), 2026-07 39.32 percent (n = 11,737), 2026-08 34.23 percent (n = 5,615), 2026-09 23.56 percent (n = 12,133), 2026-10 5.67 percent (n = 3,648)

### Module drop-off shares among dropped enrolments

- Data Analyst: never started (module 0, peak) 19.71 percent; modules 1 to 2 combined 33.03 percent
- Web Developer: never started (module 0) 18.61 percent; module 1 (peak) 18.67 percent; modules 1 to 2 combined 32.23 percent
- Python Foundations: never started (module 0, peak) 22.95 percent; modules 1 to 2 combined 34.70 percent

### Median engagement and assessment metrics (active versus dropped enrolments)

- Total activity events: 31.0 active vs 9.0 dropped
- Distinct active days: 9.0 active vs 3.0 dropped
- Capped activity time: 474.0 minutes active vs 129.0 minutes dropped
- Assessments completed: 2.0 active vs 1.0 dropped
- Mean assessment score: 79.2 active vs 77.5 dropped
- Assessment pass rate: 1.00 active vs 0.86 dropped

## 4. Snapshot eligibility and positive rates (21-day main definition)

- Training snapshot 1 (29 August 2026): 20,884 eligible enrolments (20,580 unique learners), 2,592 positives (12.41 percent)
- Training snapshot 2 (19 September 2026): 25,972 eligible enrolments (25,642 unique learners), 3,309 positives (12.74 percent)
- Pooled training set: 46,856 eligible enrolments (30,397 unique learners), 5,901 positives (12.59 percent)
- Held-out test snapshot (10 October 2026): 25,114 eligible enrolments (24,764 unique learners), 3,105 positives (12.36 percent)
- Test snapshot forward label agreement with supplied dropout flag: 99.47 percent
- Latest scoring snapshot (1 November 2026): 21,589 eligible active enrolments (21,318 unique learners), unlabelled
- Engineered modelling features: 52 total (46 numeric, 6 categorical)
- Top single-feature univariate ROC-AUC on pooled training snapshots: days since last mentorship session 0.7724 (measured only on learners with at least one mentorship session), days since last activity 0.7542 (highest absolute correlation 0.3806), 14-day activity count 0.7233, 7-day activity count 0.7116, 14-day total activity minutes 0.7080

## 5. Five-fold learner-grouped cross-validation results (training snapshots)

- Majority class baseline: PR-AUC 0.1259, ROC-AUC 0.5000, Brier 0.1259, Top-10% precision 0.0915, Top-20% precision 0.1006
- One-feature recency rule: PR-AUC 0.3992 (+/- 0.0107), ROC-AUC 0.7542, Brier 0.1876, Top-10% precision 0.4723, Top-20% precision 0.3421
- Logistic regression (balanced): PR-AUC 0.6214 (+/- 0.0175), ROC-AUC 0.8431, Brier 0.1441, Top-10% precision 0.6618, Top-20% precision 0.4338
- Random forest (balanced): PR-AUC 0.7572 (+/- 0.0094), ROC-AUC 0.9138, Brier 0.0976, Top-10% precision 0.7689, Top-20% precision 0.4927
- Histogram gradient boosting (balanced): PR-AUC 0.8084 (+/- 0.0111), ROC-AUC 0.9330, Brier 0.0811, Top-10% precision 0.8212, Top-20% precision 0.5144
- LightGBM default (balanced): PR-AUC 0.8162 (+/- 0.0094), ROC-AUC 0.9355, Brier 0.0737, Top-10% precision 0.8310, Top-20% precision 0.5202
- Tuned LightGBM (balanced weights): PR-AUC 0.8193 (+/- 0.0086), ROC-AUC 0.9365, Brier 0.0647, Top-10% precision 0.8318, OOF F2 0.7463 at threshold 0.4050
- Selected model, Tuned LightGBM (unweighted): PR-AUC 0.8214 (+/- 0.0076), ROC-AUC 0.9372, Brier 0.0457, Top-10% precision 0.8350, OOF F2 0.7444 (recall 0.8161, precision 0.5507) at threshold 0.1300
- Locked risk band cut-offs (from OOF scores): High >= 0.3822, Medium 0.1300 to 0.3822, Low < 0.1300

## 6. Held-out test snapshot metrics (10 October 2026, n = 25,114)

- Decision threshold: 0.1300
- Accuracy: 0.8962
- Precision: 0.5548
- Recall: 0.8122
- F1 score: 0.6593
- F2 score: 0.7433
- ROC-AUC: 0.9444
- PR-AUC (average precision): 0.8248
- Brier score: 0.0447
- Top-10% precision: 0.8296
- Top-10% recall: 0.6712
- Top-20% precision: 0.5132
- Top-20% recall: 0.8303
- Confusion matrix: TN 19,985, FP 2,024, FN 583, TP 2,522

## 7. Held-out test risk bands (10 October 2026)

- High (>= 0.3822): 2,474 enrolments (9.85 percent), 2,077 dropouts, 83.95 percent observed dropout rate (mean predicted 81.35 percent), captures 66.89 percent of all dropouts
- Medium (0.1300 to 0.3822): 2,072 enrolments (8.25 percent), 445 dropouts, 21.48 percent observed dropout rate (mean predicted 21.43 percent), captures 14.33 percent of all dropouts
- Low (< 0.1300): 20,568 enrolments (81.90 percent), 583 dropouts, 2.83 percent observed dropout rate (mean predicted 2.78 percent), captures 18.78 percent of all dropouts

## 8. Top 10 features by held-out permutation importance (PR-AUC drop)

1. Days in current module: 0.2471 (+/- 0.0044)
2. Days since last assessment: 0.1478 (+/- 0.0061)
3. Days since last activity: 0.0858 (+/- 0.0032)
4. Assessment retakes: 0.0841 (+/- 0.0016)
5. Days since last project submission: 0.0618 (+/- 0.0022)
6. Days since enrolment: 0.0402 (+/- 0.0013)
7. Days since last mentorship session: 0.0394 (+/- 0.0012)
8. Last assessment score: 0.0347 (+/- 0.0010)
9. Modules started: 0.0290 (+/- 0.0010)
10. Weekly hours goal: 0.0192 (+/- 0.0009)

## 9. Held-out subgroup performance

- Professional (n = 10,984, base rate 12.85 percent): ROC-AUC 0.9418, PR-AUC 0.8248, Recall 0.8129, Precision 0.5413, Top-10% precision 0.8535
- Student (n = 8,920, base rate 13.69 percent): ROC-AUC 0.9461, PR-AUC 0.8325, Recall 0.8231, Precision 0.5627, Top-10% precision 0.8711
- Organizational (n = 5,210, base rate 9.08 percent): ROC-AUC 0.9438, PR-AUC 0.8058, Recall 0.7822, Precision 0.5772, Top-10% precision 0.6756
- Data Analyst (n = 10,833, base rate 11.81 percent): ROC-AUC 0.9424, PR-AUC 0.8150, Recall 0.8022, Precision 0.5431, Top-10% precision 0.7998
- Web Developer (n = 9,667, base rate 11.99 percent): ROC-AUC 0.9375, PR-AUC 0.8115, Recall 0.8024, Precision 0.5379, Top-10% precision 0.8087
- Python Foundations (n = 4,614, base rate 14.46 percent): ROC-AUC 0.9597, PR-AUC 0.8667, Recall 0.8486, Precision 0.6099, Top-10% precision 0.9134

## 10. Latest scoring snapshot (1 November 2026, n = 21,589)

- High risk band: 8,417 enrolments (38.99 percent, mean probability 0.7997)
- Medium risk band: 4,279 enrolments (19.82 percent, mean probability 0.2299)
- Low risk band: 8,893 enrolments (41.19 percent, mean probability 0.0547)
- High-band share by pathway: Data Analyst 3,712 of 9,395 (39.51 percent), Web Developer 3,104 of 8,364 (37.11 percent), Python Foundations 1,601 of 3,830 (41.80 percent)
- High-band share by learner type: Professional 3,470 of 9,054 (38.33 percent), Student 2,918 of 7,348 (39.71 percent), Organizational 2,029 of 5,187 (39.12 percent)
- Monitoring PSI (1 November vs training): predicted probability 1.6984, days since enrolment 1.6027, days in current module 1.2100, days since last activity 1.1410, 28-day activity count 0.4950, pathway completion share 0.2220, 14-day activity count 0.1736, mentorship session count 0.0271 (elevated PSI reflects the simulated export tapering daily events from 14,222 on 26 October down to 2,148 on 31 October and 8 on 1 November)

## 11. Dropout window sensitivity (appendix)

- 14-day window (test 17 October 2026, n = 22,733, positive rate 12.80 percent): ROC-AUC 0.8737, PR-AUC 0.6421, Precision 0.3448, Recall 0.7656, F1 0.4755, Top-10% precision 0.6429; 19.94 percent (527 of 2,643) of 14-day inactive enrolments resumed activity in days 15 to 21
- 21-day main window (test 10 October 2026, n = 25,114, positive rate 12.36 percent): ROC-AUC 0.9444, PR-AUC 0.8248, Precision 0.5548, Recall 0.8122, F1 0.6593, Top-10% precision 0.8296
- 30-day window (test 1 October 2026, n = 27,131, positive rate 16.85 percent): ROC-AUC 0.9687, PR-AUC 0.9160, Precision 0.7472, Recall 0.8615, F1 0.8003, Top-10% precision 0.9948
