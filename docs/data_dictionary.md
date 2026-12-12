# Data dictionary

All source records come from a simulated EdTech platform snapshot dated 1 November 2026 (UTC), comprising 2,479,725 records across 17 JSON tables. Twelve learner-level and reference tables feed the modelling pipeline. Five organisation-level project management tables carry no learner key and are exported to CSV for wider team use only.

## 1. Source tables used for modelling

### Learners (52,843 rows)

| Field | Type | Meaning | Cleaning and handling |
| --- | --- | --- | --- |
| learner_id | integer | Pseudonymised unique learner identifier | Primary key; used as group key for cross-validation |
| org_id | float / nullable integer | Client organisation identifier | Null for individual learners; converted to organisational flag |
| cohort_id | float / nullable integer | Cohort identifier | Null for self-paced learners without a cohort |
| full_name | string | Fictional learner name | Dropped during cleaning to remove direct identifiers |
| email | string | Fictional email address | Dropped during cleaning after logging 6,839 shared email addresses across 19,836 learners |
| learner_type | string | Learner segment | Lowercase variants standardised to Professional, Student, and Organizational (457 rows updated) |
| signup_date | date | Account registration date (UTC) | Parsed to timezone-naive UTC date |
| acquisition_channel | string | Marketing or onboarding source | Eighteen raw variants mapped to 7 standard channels (7,927 rows updated) |
| prior_experience | string | Self-reported coding background | Literal string None retained as a valid category (19,771 rows); 2,115 true nulls (4.00 percent) imputed in training pipeline |
| country | string | Learner country | Code and lowercase variants standardised to 10 full country names (2,080 rows updated); 1,599 nulls (3.03 percent) imputed in pipeline |
| weekly_hours_goal | float | Self-reported weekly study hours target | Observed range 0.5 to 20.0; 1,053 nulls (1.99 percent) imputed with training median |
| has_mentor | boolean | Whether learner is assigned a mentor | Retained as numeric indicator; 2,371 learners have true with zero recorded sessions |

### Enrollments (54,864 rows, modelling grain)

| Field | Type | Meaning | Cleaning and handling |
| --- | --- | --- | --- |
| enrollment_id | integer | Unique enrolment identifier | Primary modelling unit (2,021 learners hold two enrolments in distinct pathways) |
| learner_id | integer | Foreign key to Learners | Verified zero orphans |
| pathway_id | integer | Foreign key to Pathways | Verified zero orphans |
| enrolled_date | date | Enrolment start date (UTC) | Parsed to UTC date; used for eligibility and tenure |
| status | string | Snapshot status (active, dropped, completed) | Excluded from features to prevent target leakage |
| completion_date | date | Pathway completion date (UTC) | Used strictly for snapshot eligibility and forward label window only; never as a feature |
| last_activity_date | date | Platform snapshot last activity date | Excluded from features; recency rebuilt from deduplicated activity on or before snapshot date |
| dropout_flag | boolean | Supplied dropout indicator at snapshot | Excluded from features; used only as a validation reference check |

### Learner_Activity (1,830,653 raw rows; 1,819,739 cleaned rows)

| Field | Type | Meaning | Cleaning and handling |
| --- | --- | --- | --- |
| activity_id | integer | Activity event identifier | Used for event counts after deduplication |
| learner_id | integer | Foreign key to Learners | Routed to enrollment_id via module pathway |
| activity_date | timestamp | Event timestamp (UTC) | Parsed to UTC; 10,914 exact duplicate rows (identical apart from activity_id) removed |
| activity_type | string | Event category | Trimmed and lowercased (14,748 rows updated) to login, exercise, lesson_view, project, and forum |
| module_id | integer | Foreign key to Modules | Zero nulls; maps every event unambiguously to pathway and enrolment |
| duration_minutes | float | Recorded event duration in minutes | 17,904 nulls (0.98 percent) treated as zero in duration sums; 17,736 outliers capped at 99th percentile (95.0 minutes; original maximum 720.0) |

### Module_Progress (251,656 rows)

| Field | Type | Meaning | Cleaning and handling |
| --- | --- | --- | --- |
| progress_id | integer | Module progress record identifier | Used for counts of started and completed modules |
| enrollment_id | integer | Foreign key to Enrollments | Verified zero orphans |
| module_id | integer | Foreign key to Modules | Joined to Modules for sequence order |
| started_at | timestamp | Module start timestamp (UTC) | Cut on or before snapshot date S |
| completed_at | timestamp | Module completion timestamp (UTC) | Cut on or before snapshot date S |
| status | string | Snapshot module status (completed, in progress, abandoned) | Excluded from features because abandoned appears only on dropped enrolments |
| time_spent_minutes | float | Cumulative module study time in minutes | 2,510 outliers capped at 99th percentile (589.0 minutes; original maximum 7,476.0); aggregated on modules completed on or before S |
| attempts | integer | Attempts recorded on module | Aggregated on modules completed on or before S to avoid future attempt leakage |

### Assessments (148,740 rows)

| Field | Type | Meaning | Cleaning and handling |
| --- | --- | --- | --- |
| assessment_id | integer | Assessment record identifier | Routed to enrollment_id via module pathway |
| learner_id | integer | Foreign key to Learners | Verified zero orphans |
| module_id | integer | Foreign key to Modules | Zero nulls; routed to pathway and enrolment |
| attempt_number | integer | Attempt index (1 to 3) | Attempts above 1 counted as retakes |
| score | float | Percentage score (0.0 to 100.0) | Aggregated strictly for assessments on or before S |
| passed | boolean | Pass indicator | Used for fail count and pass rate on or before S |
| assessed_at | timestamp | Assessment timestamp (UTC) | Cut on or before snapshot date S |

### Projects (47,982 rows)

| Field | Type | Meaning | Cleaning and handling |
| --- | --- | --- | --- |
| project_id | integer | Project submission identifier | Routed to enrollment_id via module pathway |
| learner_id | integer | Foreign key to Learners | Verified zero orphans |
| module_id | integer | Foreign key to Modules | Zero nulls; routed to pathway and enrolment |
| submitted_at | timestamp | Submission timestamp (UTC) | Cut on or before snapshot date S |
| review_status | string | Review outcome | Excluded from features because no review timestamp exists |
| rubric_score | float | Reviewer score | Excluded from features because reviews may occur after S |

### Mentorship_Sessions (88,704 rows)

| Field | Type | Meaning | Cleaning and handling |
| --- | --- | --- | --- |
| session_id | integer | Session identifier | Attached to every enrolment of the learner active on the session date |
| learner_id | integer | Foreign key to Learners | Verified zero orphans |
| mentor_id | integer | Foreign key to Mentors | Verified zero orphans |
| session_date | timestamp | Session timestamp (UTC) | Cut on or before snapshot date S |
| duration_minutes | integer | Session duration in minutes | Range 25 to 60 minutes |
| session_type | string | Session format (scheduled or ad hoc) | Used for ad hoc session share |
| learner_rating | float | Post-session learner rating (3.0 to 5.0) | 53,115 nulls (59.88 percent) retained alongside a missing-rating indicator |

### Reference tables

| Table | Rows | Fields used | Notes |
| --- | --- | --- | --- |
| Pathways | 3 | pathway_id, pathway_name, est_duration_weeks | Data Analyst (16 weeks), Web Developer (18 weeks), Python Foundations (8 weeks) |
| Modules | 22 | module_id, pathway_id, sequence_order | 8 modules for Data Analyst, 8 for Web Developer, 6 for Python Foundations |
| Cohorts | 129 | cohort_id, cohort_name, mentor_ratio | Cohort name used for filtering; mentor ratio used as a feature |
| Organizations | 110 | org_id, org_name, industry, seats_purchased | Organisation name used for filtering; industry and seats purchased used as features |
| Mentors | 100 | mentor_id, specialty | mentor_name and active_learners dropped during cleaning to prevent PII and snapshot leakage |

### Export-only organisation tables (not used in modelling)

| Table | Rows | Description |
| --- | --- | --- |
| Onboarding_Tasks | 1,650 | Client organisation onboarding schedule tasks |
| Stakeholders | 445 | Client organisation stakeholder register |
| Stakeholder_Concerns | 538 | Logged client concerns and resolution status |
| Communication_Plan | 840 | Scheduled client stakeholder communications |
| Risk_Register | 446 | Organisation-level delivery risk register |

## 2. Engineered modelling features (52 features per enrolment at snapshot date S)

All time-dependent features use records dated strictly on or before snapshot date S. Imputation is performed inside the scikit-learn preprocessing pipeline fitted on training snapshots only (median imputation for numeric features, constant Missing category for categorical features).

### Tenure (2 numeric features)

| Feature | Type | Definition |
| --- | --- | --- |
| days_since_enrollment | numeric | Calendar days from enrolled_date to S |
| days_since_signup | numeric | Calendar days from signup_date to S |

### Recency, frequency, duration, and activity mix (16 numeric features)

| Feature | Type | Definition |
| --- | --- | --- |
| days_since_last_activity | numeric | Calendar days from last deduplicated activity on or before S to S (falls back to enrolled_date if no activity) |
| activity_count_7d | numeric | Total deduplicated activity events in the 7-day window ending at S |
| activity_count_14d | numeric | Total deduplicated activity events in the 14-day window ending at S |
| activity_count_28d | numeric | Total deduplicated activity events in the 28-day window ending at S |
| active_days_7d | numeric | Distinct active calendar days in the 7-day window ending at S |
| active_days_14d | numeric | Distinct active calendar days in the 14-day window ending at S |
| active_days_28d | numeric | Distinct active calendar days in the 28-day window ending at S |
| total_minutes_7d | numeric | Sum of capped activity duration minutes in the 7-day window ending at S |
| total_minutes_14d | numeric | Sum of capped activity duration minutes in the 14-day window ending at S |
| total_minutes_28d | numeric | Sum of capped activity duration minutes in the 28-day window ending at S |
| activity_ratio_7d_prev7d | numeric | Smoothed ratio (activity_count_7d + 1) divided by (prior 7-day activity count + 1) |
| share_login_28d | numeric | Share of last 28-day events categorised as login (0 if no 28-day activity) |
| share_lesson_view_28d | numeric | Share of last 28-day events categorised as lesson_view |
| share_exercise_28d | numeric | Share of last 28-day events categorised as exercise |
| share_project_28d | numeric | Share of last 28-day events categorised as project |
| share_forum_28d | numeric | Share of last 28-day events categorised as forum |

### Module progress (7 numeric features)

| Feature | Type | Definition |
| --- | --- | --- |
| modules_started | numeric | Count of modules with started_at on or before S |
| modules_completed | numeric | Count of modules with completed_at on or before S |
| pathway_completion_share | numeric | modules_completed divided by total modules in the pathway |
| furthest_module_seq | numeric | Highest module sequence_order started on or before S (0 if none started) |
| days_in_current_module | numeric | Days elapsed since the latest open module started on or before S (null if no open module) |
| mean_module_attempts | numeric | Mean attempts across modules completed on or before S (null if none completed) |
| total_module_time_capped | numeric | Sum of capped time_spent_minutes across modules completed on or before S |

### Assessments (7 numeric features)

| Feature | Type | Definition |
| --- | --- | --- |
| assessment_count | numeric | Count of assessments completed on or before S |
| assessment_mean_score | numeric | Mean score across assessments on or before S (null if count is 0) |
| assessment_last_score | numeric | Score of the most recent assessment on or before S (null if count is 0) |
| assessment_fail_count | numeric | Count of failed assessments on or before S |
| assessment_pass_rate | numeric | Proportion of passed assessments on or before S (null if count is 0) |
| assessment_retake_count | numeric | Count of assessments with attempt_number greater than 1 on or before S |
| days_since_last_assessment | numeric | Calendar days from latest assessment on or before S to S (null if count is 0) |

### Projects (2 numeric features)

| Feature | Type | Definition |
| --- | --- | --- |
| project_submission_count | numeric | Count of project submissions on or before S |
| days_since_last_project | numeric | Calendar days from latest project submission on or before S to S (null if count is 0) |

### Mentorship (7 numeric features)

| Feature | Type | Definition |
| --- | --- | --- |
| mentorship_session_count | numeric | Total mentorship sessions on or before S attached while enrolment was active |
| mentorship_sessions_28d | numeric | Mentorship sessions in the 28-day window ending at S |
| days_since_last_session | numeric | Calendar days from latest mentorship session on or before S to S (null if count is 0) |
| mentorship_adhoc_share | numeric | Share of sessions on or before S that were ad hoc (0 if count is 0) |
| mentorship_mean_rating | numeric | Mean learner rating across rated sessions on or before S (null if unrated) |
| mentorship_rating_missing | numeric | Binary indicator (1 if mentorship_mean_rating is null, else 0) |
| has_mentor | numeric | Binary indicator (1 if assigned a mentor in Learners, else 0) |

### Learner and programme context (5 numeric and 6 categorical features)

| Feature | Type | Definition |
| --- | --- | --- |
| weekly_hours_goal | numeric | Self-reported weekly study hours target (nulls imputed in training pipeline) |
| is_org_learner | numeric | Binary indicator (1 if associated with an organisation, else 0) |
| cohort_mentor_ratio | numeric | Learners per mentor in the assigned cohort (null for non-cohort learners, imputed in pipeline) |
| org_seats_purchased | numeric | Contracted seats for the client organisation (0 for individual learners) |
| pathway_est_duration_weeks | numeric | Estimated pathway length in weeks (8, 16, or 18) |
| learner_type | categorical | Standardised learner segment (Professional, Student, Organizational) |
| acquisition_channel | categorical | Standardised acquisition channel (7 categories) |
| prior_experience | categorical | Coding background (Beginner, None, Intermediate; nulls imputed as Missing) |
| country_grouped | categorical | Top 8 countries plus Other (nulls imputed as Missing) |
| org_industry | categorical | Client organisation industry (Individual for non-organisational learners) |
| pathway_name | categorical | Learning pathway name (Data Analyst, Web Developer, Python Foundations) |

### Target and metadata fields (never used as model features)

| Field | Role | Definition |
| --- | --- | --- |
| target_dropout | Supervised target | 1 if zero activity in the 21 days strictly after S and not completed by S plus 21 days, else 0 |
| supplied_dropout_flag | Reference check only | Snapshot dropout_flag used solely to report label agreement |
| enrollment_id | Primary key | Pseudonymised enrolment identifier |
| learner_id | Group key and ID | Pseudonymised learner identifier used for grouped cross-validation and dashboard search |
| snapshot_date | Reference metadata | Snapshot date S (2026-08-29, 2026-09-19, 2026-10-10, or 2026-11-01) |
| pathway_id, cohort_id, cohort_name, org_id, org_name | Dashboard filters | Used for subgroup evaluation and dashboard filtering only |
