"""Local Streamlit dashboard for Code Klyro learner dropout risk prioritisation."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from klyro.config import LATEST_SCORING_PARQUET, MODEL_DIR, REPORTS_DIR
from klyro.explain import explain_single_learner, human_label
from klyro.modelling import assign_risk_bands, load_model_artifacts

st.set_page_config(
    page_title="Code Klyro Dropout Risk Prioritisation",
    layout="wide",
)


def check_optional_password() -> bool:
    """Enforce password gate when a non-empty app_password is configured in Streamlit secrets."""
    try:
        configured_password = st.secrets.get("app_password", "")
    except Exception:
        configured_password = ""

    if not configured_password:
        return True

    if st.session_state.get("authenticated", False):
        return True

    st.title("Code Klyro Dropout Risk Prioritisation")
    st.info("Restricted local dashboard. Enter the configured password to continue.")
    entered = st.text_input("Password", type="password")
    if st.button("Sign in"):
        if entered == configured_password:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    return False


@st.cache_resource
def load_artifacts():
    return load_model_artifacts(MODEL_DIR)


@st.cache_data
def load_scored_learners() -> tuple[pd.DataFrame, dict, pd.DataFrame | None]:
    pipeline, thresholds, feature_list = load_artifacts()
    df = pd.read_parquet(LATEST_SCORING_PARQUET)

    # Guard against any accidental PII columns
    for col in ("full_name", "email"):
        if col in df.columns:
            df = df.drop(columns=[col])

    probs = pipeline.predict_proba(df[feature_list])[:, 1]
    df["dropout_probability"] = probs
    df["risk_band"] = assign_risk_bands(probs, thresholds)
    df = df.sort_values("dropout_probability", ascending=False, kind="mergesort").reset_index(drop=True)
    df["risk_rank"] = np.arange(1, len(df) + 1)

    imp_path = REPORTS_DIR / "permutation_importance.csv"
    imp_df = pd.read_csv(imp_path) if imp_path.exists() else None
    return df, thresholds, imp_df


def build_json_payload(filtered_df: pd.DataFrame) -> str:
    export_cols = [
        "risk_rank",
        "enrollment_id",
        "learner_id",
        "pathway_name",
        "cohort_name",
        "org_name",
        "learner_type",
        "dropout_probability",
        "risk_band",
        "days_since_last_activity",
        "activity_count_14d",
        "pathway_completion_share",
        "has_mentor",
        "mentorship_session_count",
    ]
    available = [c for c in export_cols if c in filtered_df.columns]
    payload = filtered_df[available].copy()
    payload["dropout_probability"] = payload["dropout_probability"].round(4)
    return json.dumps(payload.to_dict(orient="records"), indent=2)


def main() -> None:
    if not check_optional_password():
        return

    pipeline, thresholds, _ = load_artifacts()
    scored_df, thresholds, imp_df = load_scored_learners()

    st.title("Code Klyro: Learner Dropout Risk Dashboard")
    st.caption(
        "Simulated learner data as of 1 November 2026. Pseudonymised learner IDs only; "
        "no names or email addresses are stored or displayed. Intended for mentor prioritisation."
    )

    # Sidebar filters
    st.sidebar.header("Filters")
    pathway_options = ["All"] + sorted(scored_df["pathway_name"].dropna().unique().tolist())
    selected_pathway = st.sidebar.selectbox("Pathway", pathway_options)

    org_options = ["All"] + sorted(scored_df["org_name"].dropna().unique().tolist())
    selected_org = st.sidebar.selectbox("Client organisation", org_options)

    cohort_pool = scored_df
    if selected_org != "All":
        cohort_pool = cohort_pool[cohort_pool["org_name"] == selected_org]
    if selected_pathway != "All":
        cohort_pool = cohort_pool[cohort_pool["pathway_name"] == selected_pathway]
    cohort_options = ["All"] + sorted(cohort_pool["cohort_name"].dropna().unique().tolist())
    selected_cohort = st.sidebar.selectbox("Cohort", cohort_options)

    band_order = ["High", "Medium", "Low"]
    selected_bands = st.sidebar.multiselect("Risk band", band_order, default=band_order)

    learner_search = st.sidebar.text_input("Search by learner ID", value="").strip()

    filtered = scored_df.copy()
    if selected_pathway != "All":
        filtered = filtered[filtered["pathway_name"] == selected_pathway]
    if selected_org != "All":
        filtered = filtered[filtered["org_name"] == selected_org]
    if selected_cohort != "All":
        filtered = filtered[filtered["cohort_name"] == selected_cohort]
    if selected_bands:
        filtered = filtered[filtered["risk_band"].isin(selected_bands)]
    else:
        filtered = filtered.iloc[0:0]
    if learner_search:
        filtered = filtered[
            filtered["learner_id"].astype(str).str.contains(learner_search, case=False, na=False)
        ]

    # Headline summary metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Filtered active enrolments", f"{len(filtered):,}")
    c2.metric("High risk", f"{int((filtered['risk_band'] == 'High').sum()):,}")
    c3.metric("Medium risk", f"{int((filtered['risk_band'] == 'Medium').sum()):,}")
    mean_prob = filtered["dropout_probability"].mean() * 100 if len(filtered) else 0.0
    c4.metric("Mean dropout probability", f"{mean_prob:.1f}%")

    st.caption(
        f"Risk band cut-offs (from training out-of-fold scores): "
        f"High >= {thresholds['high_risk_min_prob']:.4f}, "
        f"Medium >= {thresholds['medium_risk_min_prob']:.4f}, "
        f"Low < {thresholds['medium_risk_min_prob']:.4f}."
    )
    st.caption(
        "On the 1 November snapshot activity thins out at the end of the export, "
        "so High band volumes are inflated. Use the ranking rather than the counts. See the model card."
    )

    # Ranked table and JSON export
    st.subheader("Ranked at-risk enrolments")
    display_cols = [
        "risk_rank",
        "enrollment_id",
        "learner_id",
        "pathway_name",
        "cohort_name",
        "org_name",
        "learner_type",
        "dropout_probability",
        "risk_band",
        "days_since_last_activity",
        "activity_count_14d",
        "pathway_completion_share",
    ]
    table_view = filtered[display_cols].rename(
        columns={
            "risk_rank": "Rank",
            "enrollment_id": "Enrolment ID",
            "learner_id": "Learner ID",
            "pathway_name": "Pathway",
            "cohort_name": "Cohort",
            "org_name": "Organisation",
            "learner_type": "Learner type",
            "dropout_probability": "Dropout probability",
            "risk_band": "Risk band",
            "days_since_last_activity": "Days since last activity",
            "activity_count_14d": "Activities (14d)",
            "pathway_completion_share": "Pathway completion share",
        }
    )

    dl_col, count_col = st.columns([1, 3])
    with dl_col:
        st.download_button(
            label="Download filtered list (JSON)",
            data=build_json_payload(filtered),
            file_name="code_klyro_at_risk_learners.json",
            mime="application/json",
            disabled=len(filtered) == 0,
        )
    with count_col:
        st.write(f"Showing top {min(len(table_view), 500):,} of {len(table_view):,} matching enrolments.")

    st.dataframe(
        table_view.head(500),
        width="stretch",
        hide_index=True,
        column_config={
            "Dropout probability": st.column_config.ProgressColumn(
                "Dropout probability",
                min_value=0.0,
                max_value=1.0,
                format="%.3f",
            ),
            "Pathway completion share": st.column_config.NumberColumn(
                "Pathway completion share",
                format="%.2f",
            ),
        },
    )

    # Learner detail view and global feature importance
    st.divider()
    left_col, right_col = st.columns([1.2, 1.0])

    with left_col:
        st.subheader("Learner detail view")
        if len(filtered) == 0:
            st.info("Adjust the filters to inspect an individual enrolment.")
        else:
            options_df = filtered.head(200)
            option_labels = [
                f"Enrolment {int(r.enrollment_id)} | Learner {int(r.learner_id)} | "
                f"{r.pathway_name} | {r.risk_band} ({r.dropout_probability:.3f})"
                for r in options_df.itertuples()
            ]
            selected_idx = st.selectbox(
                "Select an enrolment (top 200 filtered)",
                range(len(option_labels)),
                format_func=lambda i: option_labels[i],
            )
            learner_row = options_df.iloc[[selected_idx]]
            rec = learner_row.iloc[0]

            m1, m2, m3 = st.columns(3)
            m1.metric("Dropout probability", f"{rec['dropout_probability']:.3f}")
            m2.metric("Risk band", str(rec["risk_band"]))
            m3.metric("Days since last activity", f"{rec['days_since_last_activity']:.0f}")

            key_snapshot = pd.DataFrame(
                [
                    ("Enrolment ID", str(int(rec["enrollment_id"]))),
                    ("Learner ID", str(int(rec["learner_id"]))),
                    ("Pathway", str(rec["pathway_name"])),
                    ("Cohort", str(rec["cohort_name"])),
                    ("Organisation", str(rec["org_name"])),
                    ("Learner type", str(rec["learner_type"])),
                    ("Activities in last 7 / 14 / 28 days", f"{rec['activity_count_7d']:.0f} / {rec['activity_count_14d']:.0f} / {rec['activity_count_28d']:.0f}"),
                    ("Modules started / completed", f"{rec['modules_started']:.0f} / {rec['modules_completed']:.0f}"),
                    ("Assessments / pass rate", f"{rec['assessment_count']:.0f} / {rec['assessment_pass_rate']:.2f}" if pd.notna(rec["assessment_pass_rate"]) else f"{rec['assessment_count']:.0f} / None"),
                    ("Mentorship sessions (total / 28d)", f"{rec['mentorship_session_count']:.0f} / {rec['mentorship_sessions_28d']:.0f}"),
                ],
                columns=["Attribute", "Value"],
            )
            st.dataframe(key_snapshot, width="stretch", hide_index=True)

            shap_tbl = explain_single_learner(pipeline, learner_row, top_n=8)
            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            plot_df = shap_tbl.iloc[::-1]
            colors = ["#D64550" if v > 0 else "#2E86AB" for v in plot_df["shap_contribution"]]
            ax.barh(plot_df["label"], plot_df["shap_contribution"], color=colors)
            ax.axvline(0, color="#333333", linewidth=1)
            ax.set_title("Top learner-level SHAP drivers")
            ax.set_xlabel("SHAP contribution (log-odds)")
            ax.set_ylabel("Feature")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.dataframe(
                shap_tbl[["label", "value", "direction", "shap_contribution"]].rename(
                    columns={
                        "label": "Feature",
                        "value": "Observed value",
                        "direction": "Effect on risk",
                        "shap_contribution": "SHAP value",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    with right_col:
        st.subheader("Global feature importance")
        if imp_df is not None and len(imp_df) > 0:
            top_imp = imp_df.head(12).copy()
            top_imp["label"] = top_imp["feature"].map(human_label)
            top_imp = top_imp.iloc[::-1]
            fig2, ax2 = plt.subplots(figsize=(6.2, 5.2))
            ax2.barh(
                top_imp["label"],
                top_imp["importance_mean"],
                xerr=top_imp["importance_std"],
                color="#2E86AB",
                ecolor="#555555",
                capsize=2,
            )
            ax2.set_title("Top 12 features by held-out permutation importance")
            ax2.set_xlabel("Mean average precision drop when permuted")
            ax2.set_ylabel("Feature")
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)
        else:
            st.info("Global permutation importance file not found. Run notebook 06 first.")


if __name__ == "__main__":
    main()
