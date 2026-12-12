"""Data cleaning transformations and data quality logging for Code Klyro."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import DOCS_DIR, MODELLING_TABLES

OUTLIER_CAP_QUANTILE = 0.99

LEARNER_TYPE_MAP: dict[str, str] = {
    "Professional": "Professional",
    "professional": "Professional",
    "Student": "Student",
    "student": "Student",
    "Organizational": "Organizational",
    "organizational": "Organizational",
}

ACQUISITION_CHANNEL_MAP: dict[str, str] = {
    "Organization invite": "Organization invite",
    "Social media": "Social media",
    "Social Media": "Social media",
    "instagram": "Social media",
    "social": "Social media",
    "Organic search": "Organic search",
    "Organic Search": "Organic search",
    "organic": "Organic search",
    "google": "Organic search",
    "Paid ads": "Paid ads",
    "paid": "Paid ads",
    "Ads": "Paid ads",
    "Referral": "Referral",
    "referral": "Referral",
    "friend": "Referral",
    "Newsletter": "Newsletter",
    "email": "Newsletter",
    "Admin bulk upload": "Admin bulk upload",
}

COUNTRY_MAP: dict[str, str] = {
    "Nigeria": "Nigeria",
    "NG": "Nigeria",
    "United Kingdom": "United Kingdom",
    "UK": "United Kingdom",
    "United States": "United States",
    "USA": "United States",
    "India": "India",
    "IN": "India",
    "South Africa": "South Africa",
    "south africa": "South Africa",
    "Ghana": "Ghana",
    "GH": "Ghana",
    "Kenya": "Kenya",
    "KE": "Kenya",
    "Canada": "Canada",
    "canada": "Canada",
    "Australia": "Australia",
    "australia": "Australia",
    "Ireland": "Ireland",
    "ireland": "Ireland",
}

ACTIVITY_DUP_SUBSET = [
    "learner_id",
    "activity_date",
    "activity_type",
    "module_id",
    "duration_minutes",
]


def _to_utc_naive(series: pd.Series) -> pd.Series:
    """Parse timestamps or date strings to timezone-naive UTC datetimes."""
    return pd.to_datetime(series, utc=True, errors="coerce").dt.tz_localize(None)


def _log_entry(
    step_order: int,
    table_name: str,
    issue_type: str,
    action_taken: str,
    rows_before: int,
    rows_after: int,
    rows_affected: int,
    notes: str,
) -> dict[str, Any]:
    return {
        "step_order": step_order,
        "table_name": table_name,
        "issue_type": issue_type,
        "action_taken": action_taken,
        "rows_before": int(rows_before),
        "rows_after": int(rows_after),
        "rows_affected": int(rows_affected),
        "notes": notes,
    }


def clean_all_tables(
    raw_tables: dict[str, pd.DataFrame],
    cap_quantile: float = OUTLIER_CAP_QUANTILE,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Clean all modelling tables independently and produce a structured quality log."""
    log_rows: list[dict[str, Any]] = []
    step = 0

    def add_log(
        table_name: str,
        issue_type: str,
        action_taken: str,
        rows_before: int,
        rows_after: int,
        rows_affected: int,
        notes: str,
    ) -> None:
        nonlocal step
        step += 1
        log_rows.append(
            _log_entry(
                step,
                table_name,
                issue_type,
                action_taken,
                rows_before,
                rows_after,
                rows_affected,
                notes,
            )
        )

    cleaned: dict[str, pd.DataFrame] = {}
    for name in MODELLING_TABLES:
        cleaned[name] = raw_tables[name].copy()

    # 1. Learners: log email collisions and drop PII columns
    lrn = cleaned["Learners"]
    n_lrn = len(lrn)
    email_lower = lrn["email"].astype(str).str.strip().str.lower()
    unique_shared_emails = int(email_lower[email_lower.duplicated(keep=False)].nunique())
    learners_with_shared_email = int(email_lower.duplicated(keep=False).sum())
    add_log(
        "Learners",
        "email_collisions_and_pii",
        "Logged shared emails without deduplicating by email and dropped full_name and email",
        n_lrn,
        n_lrn,
        learners_with_shared_email,
        f"{unique_shared_emails} distinct email addresses shared across {learners_with_shared_email} learners",
    )
    lrn = lrn.drop(columns=["full_name", "email"])

    # 2. Learners: standardise learner_type
    raw_lt = lrn["learner_type"].copy()
    lrn["learner_type"] = lrn["learner_type"].map(LEARNER_TYPE_MAP)
    lt_changed = int((raw_lt != lrn["learner_type"]).sum())
    add_log(
        "Learners",
        "inconsistent_labels",
        "Standardised lowercase learner_type variants to title case",
        n_lrn,
        n_lrn,
        lt_changed,
        "Mapped to Professional, Student, and Organizational",
    )

    # 3. Learners: map acquisition_channel (18 variants -> 7 channels)
    raw_ac = lrn["acquisition_channel"].copy()
    lrn["acquisition_channel"] = lrn["acquisition_channel"].map(ACQUISITION_CHANNEL_MAP)
    ac_changed = int((raw_ac != lrn["acquisition_channel"]).sum())
    add_log(
        "Learners",
        "inconsistent_labels",
        "Mapped 18 acquisition_channel variants to 7 standard channels",
        n_lrn,
        n_lrn,
        ac_changed,
        "Channels: Organization invite, Social media, Organic search, Paid ads, Referral, Newsletter, Admin bulk upload",
    )

    # 4. Learners: standardise country codes and case variants
    raw_c = lrn["country"].copy()
    lrn["country"] = lrn["country"].map(COUNTRY_MAP)
    c_changed = int(((raw_c.notna()) & (raw_c != lrn["country"])).sum())
    c_nulls = int(lrn["country"].isna().sum())
    add_log(
        "Learners",
        "inconsistent_labels",
        "Standardised country code and lowercase variants to full country names",
        n_lrn,
        n_lrn,
        c_changed,
        f"Retained {c_nulls} missing country values ({c_nulls / n_lrn * 100:.2f}%) for pipeline imputation",
    )

    # 5. Learners: preserve prior_experience 'None' distinct from nulls
    pe_none = int((lrn["prior_experience"] == "None").sum())
    pe_null = int(lrn["prior_experience"].isna().sum())
    add_log(
        "Learners",
        "valid_category_vs_missing",
        "Preserved literal string None as a valid prior_experience category separate from true nulls",
        n_lrn,
        n_lrn,
        pe_null,
        f"{pe_none} learners have prior_experience None; {pe_null} ({pe_null / n_lrn * 100:.2f}%) are true nulls for pipeline imputation",
    )

    # 6. Learners: log missing weekly_hours_goal
    wh_null = int(lrn["weekly_hours_goal"].isna().sum())
    add_log(
        "Learners",
        "missing_values",
        "Retained missing weekly_hours_goal values for training-only pipeline imputation",
        n_lrn,
        n_lrn,
        wh_null,
        f"{wh_null} missing values ({wh_null / n_lrn * 100:.2f}%); observed range {lrn['weekly_hours_goal'].min():.1f} to {lrn['weekly_hours_goal'].max():.1f}",
    )

    lrn["signup_date"] = _to_utc_naive(lrn["signup_date"])
    cleaned["Learners"] = lrn

    # 7. Enrollments: parse dates
    enr = cleaned["Enrollments"]
    enr["enrolled_date"] = _to_utc_naive(enr["enrolled_date"])
    enr["completion_date"] = _to_utc_naive(enr["completion_date"])
    enr["last_activity_date"] = _to_utc_naive(enr["last_activity_date"])
    cleaned["Enrollments"] = enr

    # 8. Learner_Activity: deduplicate exact duplicate rows (excluding activity_id)
    act = cleaned["Learner_Activity"]
    n_act_before = len(act)
    act = act.drop_duplicates(subset=ACTIVITY_DUP_SUBSET, keep="first").reset_index(drop=True)
    n_act_after = len(act)
    dups_removed = n_act_before - n_act_after
    add_log(
        "Learner_Activity",
        "exact_duplicates",
        "Removed exact duplicate activity rows identical apart from activity_id",
        n_act_before,
        n_act_after,
        dups_removed,
        f"Retained {n_act_after:,} unique activity rows",
    )

    # 9. Learner_Activity: standardise activity_type
    raw_at = act["activity_type"].copy()
    act["activity_type"] = act["activity_type"].astype(str).str.strip().str.lower()
    at_changed = int((raw_at != act["activity_type"]).sum())
    add_log(
        "Learner_Activity",
        "inconsistent_labels",
        "Trimmed whitespace and lowercased activity_type labels",
        n_act_after,
        n_act_after,
        at_changed,
        "Standardised to login, exercise, lesson_view, project, and forum",
    )

    # 10. Learner_Activity: log missing duration_minutes and cap extreme outliers
    act_dur_null = int(act["duration_minutes"].isna().sum())
    add_log(
        "Learner_Activity",
        "missing_values",
        "Retained missing activity duration_minutes values as nulls (treated as zero minutes in window sums while preserving activity counts)",
        n_act_after,
        n_act_after,
        act_dur_null,
        f"{act_dur_null} missing duration rows ({act_dur_null / n_act_after * 100:.2f}%)",
    )
    act_dur_cap = float(act["duration_minutes"].quantile(cap_quantile))
    act_dur_capped = int((act["duration_minutes"] > act_dur_cap).sum())
    act["duration_minutes_raw"] = act["duration_minutes"]
    act["duration_minutes"] = act["duration_minutes"].clip(lower=0.0, upper=act_dur_cap)
    add_log(
        "Learner_Activity",
        "outliers",
        f"Capped activity duration_minutes at the {cap_quantile * 100:.0f}th percentile ({act_dur_cap:.1f} minutes)",
        n_act_after,
        n_act_after,
        act_dur_capped,
        f"Original maximum was {act['duration_minutes_raw'].max():.1f} minutes; no rows deleted",
    )
    act = act.drop(columns=["duration_minutes_raw"])
    act["activity_date"] = _to_utc_naive(act["activity_date"])
    act["activity_day"] = act["activity_date"].dt.normalize()

    # Map Learner_Activity to enrollment_id through module_id -> Modules.pathway_id
    mod_to_pw = cleaned["Modules"].set_index("module_id")["pathway_id"]
    enr_key = enr[["enrollment_id", "learner_id", "pathway_id"]]
    act["pathway_id"] = act["module_id"].map(mod_to_pw)
    act = act.merge(enr_key, on=["learner_id", "pathway_id"], how="left")
    unmapped_act = int(act["enrollment_id"].isna().sum())
    if unmapped_act > 0:
        raise ValueError(f"Unmapped Learner_Activity rows: {unmapped_act}")
    cleaned["Learner_Activity"] = act

    # 11. Module_Progress: parse dates and cap time_spent_minutes
    mp = cleaned["Module_Progress"]
    n_mp = len(mp)
    mp["started_at"] = _to_utc_naive(mp["started_at"])
    mp["completed_at"] = _to_utc_naive(mp["completed_at"])
    mp["started_day"] = mp["started_at"].dt.normalize()
    mp["completed_day"] = mp["completed_at"].dt.normalize()
    mp_cap = float(mp["time_spent_minutes"].quantile(cap_quantile))
    mp_capped = int((mp["time_spent_minutes"] > mp_cap).sum())
    mp_orig_max = float(mp["time_spent_minutes"].max())
    mp["time_spent_minutes"] = mp["time_spent_minutes"].clip(lower=0.0, upper=mp_cap)
    add_log(
        "Module_Progress",
        "outliers",
        f"Capped module time_spent_minutes at the {cap_quantile * 100:.0f}th percentile ({mp_cap:.1f} minutes)",
        n_mp,
        n_mp,
        mp_capped,
        f"Original maximum was {mp_orig_max:.1f} minutes; no rows deleted",
    )
    cleaned["Module_Progress"] = mp

    # 12. Assessments: parse dates and map to enrollment_id
    asmt = cleaned["Assessments"]
    asmt["assessed_at"] = _to_utc_naive(asmt["assessed_at"])
    asmt["assessed_day"] = asmt["assessed_at"].dt.normalize()
    asmt["pathway_id"] = asmt["module_id"].map(mod_to_pw)
    asmt = asmt.merge(enr_key, on=["learner_id", "pathway_id"], how="left")
    if int(asmt["enrollment_id"].isna().sum()) > 0:
        raise ValueError("Unmapped Assessments rows detected")
    cleaned["Assessments"] = asmt

    # 13. Projects: parse dates and map to enrollment_id (review_status and rubric_score excluded from features)
    proj = cleaned["Projects"]
    proj["submitted_at"] = _to_utc_naive(proj["submitted_at"])
    proj["submitted_day"] = proj["submitted_at"].dt.normalize()
    proj["pathway_id"] = proj["module_id"].map(mod_to_pw)
    proj = proj.merge(enr_key, on=["learner_id", "pathway_id"], how="left")
    if int(proj["enrollment_id"].isna().sum()) > 0:
        raise ValueError("Unmapped Projects rows detected")
    cleaned["Projects"] = proj

    # 14. Mentorship_Sessions: parse dates and log missing ratings + has_mentor mismatch
    ms = cleaned["Mentorship_Sessions"]
    n_ms = len(ms)
    ms["session_date"] = _to_utc_naive(ms["session_date"])
    ms["session_day"] = ms["session_date"].dt.normalize()
    ms_rating_null = int(ms["learner_rating"].isna().sum())
    add_log(
        "Mentorship_Sessions",
        "missing_values",
        "Retained missing learner_rating values and added a missing-rating indicator in feature engineering",
        n_ms,
        n_ms,
        ms_rating_null,
        f"{ms_rating_null} sessions without ratings ({ms_rating_null / n_ms * 100:.2f}%)",
    )
    cleaned["Mentorship_Sessions"] = ms

    learners_with_sessions = set(ms["learner_id"].unique())
    mentor_no_sess = int((lrn["has_mentor"] & ~lrn["learner_id"].isin(learners_with_sessions)).sum())
    add_log(
        "Learners",
        "mentor_assignment_without_sessions",
        "Retained has_mentor flag and added session-based features to distinguish assigned vs active mentorship",
        n_lrn,
        n_lrn,
        mentor_no_sess,
        f"{mentor_no_sess} learners have has_mentor true with zero mentorship sessions",
    )

    # 15. Enrollments: log never-started enrolments (retained)
    has_act = set(act["enrollment_id"].unique())
    has_mp = set(mp["enrollment_id"].unique())
    never_started = int((~enr["enrollment_id"].isin(has_act) & ~enr["enrollment_id"].isin(has_mp)).sum())
    add_log(
        "Enrollments",
        "never_started_enrollments",
        "Retained enrolments with no activity and no module progress",
        len(enr),
        len(enr),
        never_started,
        f"{never_started} enrolments ({never_started / len(enr) * 100:.2f}%) never recorded any activity or module progress",
    )

    # 16. Mentors: remove mentor_name (PII-like) and active_learners (snapshot leakage trap)
    mentors = cleaned["Mentors"].drop(columns=["mentor_name", "active_learners"])
    cleaned["Mentors"] = mentors
    add_log(
        "Mentors",
        "pii_and_leakage_field",
        "Dropped mentor_name and snapshot active_learners count from cleaned reference table",
        len(mentors),
        len(mentors),
        len(mentors),
        "Prevents snapshot leakage from current mentor caseload",
    )

    # Parse dates on Cohorts and Organizations
    coh = cleaned["Cohorts"]
    coh["start_date"] = _to_utc_naive(coh["start_date"])
    coh["end_date"] = _to_utc_naive(coh["end_date"])
    cleaned["Cohorts"] = coh

    org = cleaned["Organizations"]
    org["contract_start_date"] = _to_utc_naive(org["contract_start_date"])
    org["go_live_date"] = _to_utc_naive(org["go_live_date"])
    cleaned["Organizations"] = org

    quality_log_df = pd.DataFrame(log_rows)
    return cleaned, quality_log_df


def save_quality_log(quality_log_df: pd.DataFrame) -> None:
    """Save the data quality log CSV to docs/data_quality_log.csv."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    quality_log_df.to_csv(DOCS_DIR / "data_quality_log.csv", index=False)
