"""Learner-level SHAP explanations and human-readable feature labels."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from .features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES

FEATURE_LABELS: dict[str, str] = {
    "days_since_enrollment": "Days since enrolment",
    "days_since_signup": "Days since signup",
    "days_since_last_activity": "Days since last activity",
    "activity_count_7d": "Activity count (last 7 days)",
    "activity_count_14d": "Activity count (last 14 days)",
    "activity_count_28d": "Activity count (last 28 days)",
    "active_days_7d": "Active days (last 7 days)",
    "active_days_14d": "Active days (last 14 days)",
    "active_days_28d": "Active days (last 28 days)",
    "total_minutes_7d": "Activity minutes (last 7 days)",
    "total_minutes_14d": "Activity minutes (last 14 days)",
    "total_minutes_28d": "Activity minutes (last 28 days)",
    "activity_ratio_7d_prev7d": "Recent activity ratio (last 7d vs prior 7d)",
    "share_login_28d": "Login share (last 28 days)",
    "share_lesson_view_28d": "Lesson view share (last 28 days)",
    "share_exercise_28d": "Exercise share (last 28 days)",
    "share_project_28d": "Project activity share (last 28 days)",
    "share_forum_28d": "Forum share (last 28 days)",
    "modules_started": "Modules started",
    "modules_completed": "Modules completed",
    "pathway_completion_share": "Pathway completion share",
    "furthest_module_seq": "Furthest module reached",
    "days_in_current_module": "Days in current module",
    "mean_module_attempts": "Mean attempts on completed modules",
    "total_module_time_capped": "Completed module time (minutes)",
    "assessment_count": "Assessments completed",
    "assessment_mean_score": "Mean assessment score",
    "assessment_last_score": "Last assessment score",
    "assessment_fail_count": "Failed assessments",
    "assessment_pass_rate": "Assessment pass rate",
    "assessment_retake_count": "Assessment retakes",
    "days_since_last_assessment": "Days since last assessment",
    "project_submission_count": "Project submissions",
    "days_since_last_project": "Days since last project submission",
    "mentorship_session_count": "Mentorship sessions (total)",
    "mentorship_sessions_28d": "Mentorship sessions (last 28 days)",
    "days_since_last_session": "Days since last mentorship session",
    "mentorship_adhoc_share": "Ad hoc mentorship share",
    "mentorship_mean_rating": "Mean mentorship rating",
    "mentorship_rating_missing": "Mentorship rating missing indicator",
    "has_mentor": "Assigned mentor flag",
    "weekly_hours_goal": "Weekly hours goal",
    "is_org_learner": "Organisational learner flag",
    "cohort_mentor_ratio": "Cohort mentor ratio",
    "org_seats_purchased": "Organisation seats purchased",
    "pathway_est_duration_weeks": "Pathway estimated duration (weeks)",
    "learner_type": "Learner type",
    "acquisition_channel": "Acquisition channel",
    "prior_experience": "Prior experience",
    "country_grouped": "Country group",
    "org_industry": "Organisation industry",
    "pathway_name": "Pathway",
}


def human_label(feature_name: str) -> str:
    """Return a plain-English label for a model feature."""
    return FEATURE_LABELS.get(feature_name, feature_name.replace("_", " ").capitalize())


def _map_encoded_to_parent(encoded_names: list[str]) -> list[str]:
    """Map one-hot encoded column names back to their original parent feature names."""
    num_set = set(NUMERIC_FEATURES)
    cat_prefixes = sorted(CATEGORICAL_FEATURES, key=len, reverse=True)
    parents = []
    for name in encoded_names:
        if name in num_set:
            parents.append(name)
            continue
        matched = name
        for cat in cat_prefixes:
            if name.startswith(f"{cat}_"):
                matched = cat
                break
        parents.append(matched)
    return parents


def compute_grouped_shap_values(
    pipeline: Pipeline,
    X: pd.DataFrame,
) -> pd.DataFrame:
    """Compute SHAP values aggregated back to the original 52 modelling features."""
    pre = pipeline.named_steps["pre"]
    clf = pipeline.named_steps["clf"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X_trans = pre.transform(X[FEATURE_COLUMNS])
        encoded_names = list(pre.get_feature_names_out())
        explainer = shap.TreeExplainer(clf)
        raw_shap = explainer.shap_values(X_trans)

    if isinstance(raw_shap, list):
        shap_arr = np.asarray(raw_shap[1], dtype=float)
    elif getattr(raw_shap, "ndim", 2) == 3:
        shap_arr = np.asarray(raw_shap[:, :, 1], dtype=float)
    else:
        shap_arr = np.asarray(raw_shap, dtype=float)

    parent_names = _map_encoded_to_parent(encoded_names)
    grouped = pd.DataFrame(0.0, index=X.index, columns=FEATURE_COLUMNS)
    for col_idx, parent in enumerate(parent_names):
        if parent in grouped.columns:
            grouped[parent] += shap_arr[:, col_idx]
    return grouped


def format_top_drivers(
    shap_row: pd.Series,
    top_n: int = 3,
) -> str:
    """Format the top N absolute SHAP drivers for a single learner as a readable string."""
    order = shap_row.abs().sort_values(ascending=False).head(top_n).index
    parts = []
    for feat in order:
        val = float(shap_row[feat])
        direction = "increases risk" if val > 0 else "reduces risk"
        parts.append(f"{human_label(feat)} ({direction}, {val:+.2f})")
    return "; ".join(parts)


def batch_top_drivers(
    pipeline: Pipeline,
    X: pd.DataFrame,
    top_n: int = 3,
    batch_size: int = 5000,
) -> list[str]:
    """Compute formatted top drivers for a large table in memory-safe batches."""
    results: list[str] = []
    n = len(X)
    for start in range(0, n, batch_size):
        chunk = X.iloc[start : start + batch_size]
        shap_df = compute_grouped_shap_values(pipeline, chunk)
        arr = shap_df.to_numpy()
        cols = list(shap_df.columns)
        abs_arr = np.abs(arr)
        top_idx = np.argsort(-abs_arr, axis=1)[:, :top_n]
        for row_i in range(len(chunk)):
            parts = []
            for j in top_idx[row_i]:
                feat = cols[j]
                val = float(arr[row_i, j])
                direction = "increases risk" if val > 0 else "reduces risk"
                parts.append(f"{human_label(feat)} ({direction}, {val:+.2f})")
            results.append("; ".join(parts))
    return results


def explain_single_learner(
    pipeline: Pipeline,
    row_df: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return a sorted table of top feature contributions for one learner."""
    shap_df = compute_grouped_shap_values(pipeline, row_df)
    shap_row = shap_df.iloc[0]
    raw_row = row_df.iloc[0]
    order = shap_row.abs().sort_values(ascending=False).head(top_n).index
    records: list[dict[str, Any]] = []
    for feat in order:
        val = raw_row[feat]
        if pd.isna(val):
            display_val = "Missing"
        elif isinstance(val, (float, np.floating)):
            display_val = f"{val:.2f}"
        else:
            display_val = str(val)
        contrib = float(shap_row[feat])
        records.append(
            {
                "feature": feat,
                "label": human_label(feat),
                "value": display_val,
                "shap_contribution": contrib,
                "direction": "Increases risk" if contrib > 0 else "Reduces risk",
            }
        )
    return pd.DataFrame(records)
