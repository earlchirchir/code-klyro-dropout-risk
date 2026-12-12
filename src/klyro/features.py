"""Snapshot-based feature engineering and leak-free target construction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DROPOUT_WINDOW_DAYS

TOP_COUNTRIES = (
    "Nigeria",
    "United Kingdom",
    "United States",
    "India",
    "South Africa",
    "Ghana",
    "Kenya",
    "Canada",
)

ACTIVITY_TYPES = ("login", "lesson_view", "exercise", "project", "forum")

NUMERIC_FEATURES: list[str] = [
    "days_since_enrollment",
    "days_since_signup",
    "days_since_last_activity",
    "activity_count_7d",
    "activity_count_14d",
    "activity_count_28d",
    "active_days_7d",
    "active_days_14d",
    "active_days_28d",
    "total_minutes_7d",
    "total_minutes_14d",
    "total_minutes_28d",
    "activity_ratio_7d_prev7d",
    "share_login_28d",
    "share_lesson_view_28d",
    "share_exercise_28d",
    "share_project_28d",
    "share_forum_28d",
    "modules_started",
    "modules_completed",
    "pathway_completion_share",
    "furthest_module_seq",
    "days_in_current_module",
    "mean_module_attempts",
    "total_module_time_capped",
    "assessment_count",
    "assessment_mean_score",
    "assessment_last_score",
    "assessment_fail_count",
    "assessment_pass_rate",
    "assessment_retake_count",
    "days_since_last_assessment",
    "project_submission_count",
    "days_since_last_project",
    "mentorship_session_count",
    "mentorship_sessions_28d",
    "days_since_last_session",
    "mentorship_adhoc_share",
    "mentorship_mean_rating",
    "mentorship_rating_missing",
    "has_mentor",
    "weekly_hours_goal",
    "is_org_learner",
    "cohort_mentor_ratio",
    "org_seats_purchased",
    "pathway_est_duration_weeks",
]

CATEGORICAL_FEATURES: list[str] = [
    "learner_type",
    "acquisition_channel",
    "prior_experience",
    "country_grouped",
    "org_industry",
    "pathway_name",
]

FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

META_COLUMNS: list[str] = [
    "enrollment_id",
    "learner_id",
    "snapshot_date",
    "pathway_id",
    "cohort_id",
    "cohort_name",
    "org_id",
    "org_name",
]


def _group_country(series: pd.Series) -> pd.Series:
    """Keep top countries and group smaller countries into Other while preserving nulls."""
    return series.where(series.isna() | series.isin(TOP_COUNTRIES), "Other")


def build_snapshot_dataset(
    cleaned_tables: dict[str, pd.DataFrame],
    snapshot_date: str,
    window_days: int = DROPOUT_WINDOW_DAYS,
    include_label: bool = True,
) -> pd.DataFrame:
    """Build leak-free features (and optionally forward dropout labels) at snapshot S."""
    S = pd.Timestamp(snapshot_date)

    enr = cleaned_tables["Enrollments"].copy()
    lrn = cleaned_tables["Learners"].copy()
    act = cleaned_tables["Learner_Activity"]
    mp = cleaned_tables["Module_Progress"]
    asmt = cleaned_tables["Assessments"]
    proj = cleaned_tables["Projects"]
    ms = cleaned_tables["Mentorship_Sessions"]
    pw = cleaned_tables["Pathways"]
    mod = cleaned_tables["Modules"]
    coh = cleaned_tables["Cohorts"]
    org = cleaned_tables["Organizations"]

    # 1. Cut activity on or before S to determine eligibility and activity features
    act_pre = act[act["activity_day"] <= S]
    last_act_pre = act_pre.groupby("enrollment_id")["activity_day"].max()

    base = enr[
        (enr["enrolled_date"] <= S)
        & (enr["completion_date"].isna() | (enr["completion_date"] > S))
    ][["enrollment_id", "learner_id", "pathway_id", "enrolled_date", "completion_date", "dropout_flag"]].copy()

    base["last_act_pre"] = base["enrollment_id"].map(last_act_pre)
    ref_day = base["last_act_pre"].fillna(base["enrolled_date"])
    base["days_since_last_activity"] = (S - ref_day).dt.days.astype(float)

    # Eligibility: not already inactive for more than window_days at S
    base = base[base["days_since_last_activity"] <= window_days].copy()
    elig_ids = set(base["enrollment_id"].unique())
    elig_learners = set(base["learner_id"].unique())

    base["snapshot_date"] = snapshot_date
    base["days_since_enrollment"] = (S - base["enrolled_date"]).dt.days.astype(float)

    # 2. Forward label if requested (strictly future window: S exclusive to S + window_days inclusive)
    if include_label:
        end_win = S + pd.Timedelta(days=window_days)
        act_fut = act[(act["activity_day"] > S) & (act["activity_day"] <= end_win)]
        active_in_window = set(act_fut["enrollment_id"].unique())
        completed_in_window = base["completion_date"].notna() & (base["completion_date"] <= end_win)
        base["target_dropout"] = (
            (~base["enrollment_id"].isin(active_in_window)) & (~completed_in_window)
        ).astype(int)
        base["supplied_dropout_flag"] = base["dropout_flag"].astype(int)

    # 3. Activity recency, frequency, duration, trend ratio, and 28-day activity type shares
    act_elig = act_pre[act_pre["enrollment_id"].isin(elig_ids)].copy()
    act_elig["days_ago"] = (S - act_elig["activity_day"]).dt.days
    act_elig["dur_zero"] = act_elig["duration_minutes"].fillna(0.0)

    for w in (7, 14, 28):
        sub = act_elig[act_elig["days_ago"] < w]
        agg = sub.groupby("enrollment_id").agg(
            cnt=("activity_id", "count"),
            days=("activity_day", "nunique"),
            mins=("dur_zero", "sum"),
        )
        base[f"activity_count_{w}d"] = base["enrollment_id"].map(agg["cnt"]).fillna(0.0)
        base[f"active_days_{w}d"] = base["enrollment_id"].map(agg["days"]).fillna(0.0)
        base[f"total_minutes_{w}d"] = base["enrollment_id"].map(agg["mins"]).fillna(0.0)

    prev7 = act_elig[(act_elig["days_ago"] >= 7) & (act_elig["days_ago"] < 14)]
    prev7_cnt = prev7.groupby("enrollment_id")["activity_id"].count()
    prev7_series = base["enrollment_id"].map(prev7_cnt).fillna(0.0)
    base["activity_ratio_7d_prev7d"] = (base["activity_count_7d"] + 1.0) / (prev7_series + 1.0)

    sub28 = act_elig[act_elig["days_ago"] < 28]
    type_counts = (
        sub28.groupby(["enrollment_id", "activity_type"])["activity_id"]
        .count()
        .unstack(fill_value=0)
    )
    denom28 = base["activity_count_28d"].replace(0.0, np.nan)
    for atype in ACTIVITY_TYPES:
        col_cnt = base["enrollment_id"].map(type_counts[atype]) if atype in type_counts.columns else 0.0
        col_cnt = pd.Series(col_cnt, index=base.index).fillna(0.0)
        base[f"share_{atype}_28d"] = (col_cnt / denom28).fillna(0.0)

    # 4. Module progress features cut at S (never uses Module_Progress.status)
    mod_seq = mod.set_index("module_id")["sequence_order"]
    pw_mod_cnt = mod.groupby("pathway_id")["module_id"].count()

    mp_pre = mp[(mp["enrollment_id"].isin(elig_ids)) & (mp["started_day"] <= S)].copy()
    mp_pre["seq"] = mp_pre["module_id"].map(mod_seq)
    mp_pre["completed_before_S"] = mp_pre["completed_day"].notna() & (mp_pre["completed_day"] <= S)

    mp_started_agg = mp_pre.groupby("enrollment_id").agg(
        modules_started=("progress_id", "count"),
        furthest_module_seq=("seq", "max"),
    )
    base["modules_started"] = base["enrollment_id"].map(mp_started_agg["modules_started"]).fillna(0.0)
    base["furthest_module_seq"] = base["enrollment_id"].map(mp_started_agg["furthest_module_seq"]).fillna(0.0)

    mp_comp = mp_pre[mp_pre["completed_before_S"]]
    mp_comp_agg = mp_comp.groupby("enrollment_id").agg(
        modules_completed=("progress_id", "count"),
        mean_module_attempts=("attempts", "mean"),
        total_module_time_capped=("time_spent_minutes", "sum"),
    )
    base["modules_completed"] = base["enrollment_id"].map(mp_comp_agg["modules_completed"]).fillna(0.0)
    base["pathway_completion_share"] = (
        base["modules_completed"] / base["pathway_id"].map(pw_mod_cnt)
    ).astype(float)
    base["mean_module_attempts"] = base["enrollment_id"].map(mp_comp_agg["mean_module_attempts"])
    base["total_module_time_capped"] = (
        base["enrollment_id"].map(mp_comp_agg["total_module_time_capped"]).fillna(0.0)
    )

    # Current open module at S: started <= S and not completed <= S
    mp_open = mp_pre[~mp_pre["completed_before_S"]]
    open_start = mp_open.groupby("enrollment_id")["started_day"].max()
    base["days_in_current_module"] = (S - base["enrollment_id"].map(open_start)).dt.days.astype(float)

    # 5. Assessments before S
    asmt_pre = asmt[(asmt["enrollment_id"].isin(elig_ids)) & (asmt["assessed_day"] <= S)].copy()
    if len(asmt_pre) > 0:
        asmt_pre["failed"] = (~asmt_pre["passed"]).astype(int)
        asmt_pre["retake"] = (asmt_pre["attempt_number"] > 1).astype(int)
        asmt_agg = asmt_pre.groupby("enrollment_id").agg(
            assessment_count=("assessment_id", "count"),
            assessment_mean_score=("score", "mean"),
            assessment_fail_count=("failed", "sum"),
            assessment_pass_rate=("passed", "mean"),
            assessment_retake_count=("retake", "sum"),
            last_asmt_day=("assessed_day", "max"),
        )
        asmt_last = (
            asmt_pre.sort_values(["assessed_at", "assessment_id"])
            .groupby("enrollment_id")["score"]
            .last()
        )
        base["assessment_count"] = base["enrollment_id"].map(asmt_agg["assessment_count"]).fillna(0.0)
        base["assessment_mean_score"] = base["enrollment_id"].map(asmt_agg["assessment_mean_score"])
        base["assessment_last_score"] = base["enrollment_id"].map(asmt_last)
        base["assessment_fail_count"] = base["enrollment_id"].map(asmt_agg["assessment_fail_count"]).fillna(0.0)
        base["assessment_pass_rate"] = base["enrollment_id"].map(asmt_agg["assessment_pass_rate"])
        base["assessment_retake_count"] = base["enrollment_id"].map(asmt_agg["assessment_retake_count"]).fillna(0.0)
        base["days_since_last_assessment"] = (
            S - base["enrollment_id"].map(asmt_agg["last_asmt_day"])
        ).dt.days.astype(float)
    else:
        for col in (
            "assessment_count",
            "assessment_fail_count",
            "assessment_retake_count",
        ):
            base[col] = 0.0
        for col in (
            "assessment_mean_score",
            "assessment_last_score",
            "assessment_pass_rate",
            "days_since_last_assessment",
        ):
            base[col] = np.nan

    # 6. Projects before S (submissions count and timing only; never review_status or rubric_score)
    proj_pre = proj[(proj["enrollment_id"].isin(elig_ids)) & (proj["submitted_day"] <= S)]
    if len(proj_pre) > 0:
        proj_agg = proj_pre.groupby("enrollment_id").agg(
            project_submission_count=("project_id", "count"),
            last_proj_day=("submitted_day", "max"),
        )
        base["project_submission_count"] = (
            base["enrollment_id"].map(proj_agg["project_submission_count"]).fillna(0.0)
        )
        base["days_since_last_project"] = (
            S - base["enrollment_id"].map(proj_agg["last_proj_day"])
        ).dt.days.astype(float)
    else:
        base["project_submission_count"] = 0.0
        base["days_since_last_project"] = np.nan

    # 7. Mentorship before S attached to every enrolment active on the session date
    ms_pre = ms[(ms["learner_id"].isin(elig_learners)) & (ms["session_day"] <= S)].copy()
    if len(ms_pre) > 0:
        ms_joined = ms_pre.merge(
            base[["enrollment_id", "learner_id", "enrolled_date", "completion_date"]],
            on="learner_id",
            how="inner",
        )
        # Active on session_day: enrolled <= session_day (and since base already excludes completion <= S,
        # every eligible enrolment is incomplete on every session_day <= S)
        ms_joined = ms_joined[ms_joined["enrolled_date"] <= ms_joined["session_day"]].copy()
        ms_joined["is_adhoc"] = (ms_joined["session_type"] == "ad hoc").astype(float)
        ms_joined["in_28d"] = ((S - ms_joined["session_day"]).dt.days < 28).astype(float)

        ms_agg = ms_joined.groupby("enrollment_id").agg(
            mentorship_session_count=("session_id", "count"),
            mentorship_sessions_28d=("in_28d", "sum"),
            last_sess_day=("session_day", "max"),
            mentorship_adhoc_share=("is_adhoc", "mean"),
            mentorship_mean_rating=("learner_rating", "mean"),
        )
        base["mentorship_session_count"] = (
            base["enrollment_id"].map(ms_agg["mentorship_session_count"]).fillna(0.0)
        )
        base["mentorship_sessions_28d"] = (
            base["enrollment_id"].map(ms_agg["mentorship_sessions_28d"]).fillna(0.0)
        )
        base["days_since_last_session"] = (
            S - base["enrollment_id"].map(ms_agg["last_sess_day"])
        ).dt.days.astype(float)
        base["mentorship_adhoc_share"] = (
            base["enrollment_id"].map(ms_agg["mentorship_adhoc_share"]).fillna(0.0)
        )
        base["mentorship_mean_rating"] = base["enrollment_id"].map(ms_agg["mentorship_mean_rating"])
    else:
        base["mentorship_session_count"] = 0.0
        base["mentorship_sessions_28d"] = 0.0
        base["days_since_last_session"] = np.nan
        base["mentorship_adhoc_share"] = 0.0
        base["mentorship_mean_rating"] = np.nan

    base["mentorship_rating_missing"] = base["mentorship_mean_rating"].isna().astype(float)

    # 8. Learner, cohort, organisation, and pathway context
    base = base.merge(
        lrn[
            [
                "learner_id",
                "org_id",
                "cohort_id",
                "learner_type",
                "signup_date",
                "acquisition_channel",
                "prior_experience",
                "country",
                "weekly_hours_goal",
                "has_mentor",
            ]
        ],
        on="learner_id",
        how="left",
    )
    base["days_since_signup"] = (S - base["signup_date"]).dt.days.astype(float)
    base["has_mentor"] = base["has_mentor"].astype(float)
    base["country_grouped"] = _group_country(base["country"])
    base["is_org_learner"] = base["org_id"].notna().astype(float)

    base = base.merge(
        coh[["cohort_id", "cohort_name", "mentor_ratio"]].rename(
            columns={"mentor_ratio": "cohort_mentor_ratio"}
        ),
        on="cohort_id",
        how="left",
    )
    base["cohort_name"] = base["cohort_name"].fillna("No cohort")

    base = base.merge(
        org[["org_id", "org_name", "industry", "seats_purchased"]].rename(
            columns={
                "industry": "org_industry",
                "seats_purchased": "org_seats_purchased",
            }
        ),
        on="org_id",
        how="left",
    )
    base["org_name"] = base["org_name"].fillna("Individual")
    base["org_industry"] = base["org_industry"].fillna("Individual")
    base["org_seats_purchased"] = base["org_seats_purchased"].fillna(0.0)

    base = base.merge(
        pw[["pathway_id", "pathway_name", "est_duration_weeks"]].rename(
            columns={"est_duration_weeks": "pathway_est_duration_weeks"}
        ),
        on="pathway_id",
        how="left",
    )

    out_cols = list(META_COLUMNS) + list(FEATURE_COLUMNS)
    if include_label:
        out_cols += ["target_dropout", "supplied_dropout_flag"]

    return base[out_cols].reset_index(drop=True)
