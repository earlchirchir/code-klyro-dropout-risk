# Operations and refresh runbook

This runbook documents how to rebuild the Code Klyro dropout risk pipeline from raw simulated JSON exports, rescore active enrolments on a monthly schedule, monitor model health, and resolve common runtime issues. All paths are relative to the repository root.

## 1. Environment setup

1. Create or activate a Python 3.14 environment.
2. Install required packages from requirements.txt:

```
pip install -r requirements.txt
```

If using uv:

```
uv pip install -r requirements.txt
```

3. Verify the raw simulated archive is placed at data/raw/Code Klyro.zip before running notebooks 01 through 05. A fresh clone without the raw archive can still run the Streamlit dashboard and inspect saved evaluation reports because model artefacts, report CSVs, and the latest scoring feature table are tracked in version control.

## 2. Full pipeline rebuild from raw data

Run the notebooks top to bottom in exact order using the configured Jupyter kernel:

1. notebooks/01_data_extraction.ipynb: unpacks data/raw/Code Klyro.zip, loads all 17 JSON tables, verifies foreign keys, and exports every table to CSV in data/interim/.
2. notebooks/02_data_cleaning.ipynb: cleans the 12 modelling tables, logs all quality actions to docs/data_quality_log.csv, drops direct personal identifiers, and saves cleaned parquet files to data/processed/.
3. notebooks/03_eda.ipynb: generates exploratory figures in reports/figures/ and verifies the rebuilt 21-day dropout rule against the supplied flag.
4. notebooks/04_feature_engineering.ipynb: builds the pooled training feature table, held-out test feature table, and latest scoring feature table (data/processed/scoring_features_latest.parquet), and runs temporal leakage checks.
5. notebooks/05_modelling.ipynb: runs 5-fold grouped cross-validation, hyperparameter tuning, imbalance weighting comparison, out-of-fold threshold selection, and saves model/dropout_model.joblib, model/feature_list.json, and model/thresholds.json.
6. notebooks/06_validation.ipynb: scores the held-out test snapshot once, computes all evaluation metrics, curves, calibration, permutation importance, subgroup checks, and exports the ranked test list and model/evaluation_summary.json.
7. notebooks/07_deployment_and_monitoring.ipynb: scores the latest eligible enrolments and writes the latest risk band summary and PSI drift baseline to reports/.
8. notebooks/appendix_dropout_window_sensitivity.ipynb: repeats label generation and model scoring for 14-day and 30-day inactivity windows for sensitivity comparison.

## 3. Running the local Streamlit dashboard

Start the dashboard from the repository root:

```
streamlit run app/streamlit_app.py
```

The app runs locally only and must not be deployed publicly. To enable the optional password gate locally:

1. Copy .streamlit/secrets.toml.example to .streamlit/secrets.toml.
2. Set a non-empty value for app_password inside .streamlit/secrets.toml.
3. Confirm .streamlit/secrets.toml remains gitignored before committing any changes.

## 4. Monthly rescoring workflow

When a new monthly platform JSON export arrives:

1. Archive the previous raw zip outside the repository and place the new export zip at data/raw/Code Klyro.zip.
2. Update DATA_SNAPSHOT_DATE and SCORING_SNAPSHOT in src/klyro/config.py to the new export date (UTC).
3. Run notebooks 01, 02, and 04 to extract, clean, and regenerate data/processed/scoring_features_latest.parquet using the shared feature function in src/klyro/features.py.
4. Run notebook 07 to score the refreshed active enrolments with the existing model/dropout_model.joblib and model/thresholds.json.
5. Launch the local Streamlit dashboard and verify total eligible enrolments, High and Medium risk band volumes, and JSON download output.

## 5. Monitoring metrics and retraining triggers

Track the following checks at each monthly rescoring cycle and once 21-day forward outcomes mature:

1. Data volume and schema check: verify all 12 modelling tables load with zero orphan foreign keys and expected column schemas.
2. Feature drift check (Population Stability Index, PSI): compute PSI on predicted dropout probability and the seven monitored predictors (days since last activity, 14-day and 28-day activity counts, pathway completion share, days since enrolment, days in current module, and mentorship session count) against the training baseline. Investigate if PSI exceeds 0.10; trigger retraining if PSI exceeds 0.25 on two or more core features.
3. Score distribution shift: compare the share of active enrolments assigned to the High risk band against the training baseline of roughly 10 percent. Investigate if the High band share moves below 6 percent or above 16 percent.
4. Realised performance check (21 days after scoring): join matured dropout outcomes back to scored snapshots. Trigger retraining if held-out PR-AUC drops by more than 0.05 below the test baseline, ROC-AUC drops below 0.80, or observed dropout rate in the High risk band falls below 2.5 times the overall base rate.
5. Scheduled refresh: retrain at least once per quarter on the two most recent complete historical snapshots (holding out the newest complete snapshot for out-of-time validation), and update model/thresholds.json from out-of-fold training scores only.

## 6. Troubleshooting

1. FileNotFoundError for raw JSON tables: confirm data/raw/Code Klyro.zip exists and run notebooks/01_data_extraction.ipynb first.
2. Missing scoring table in Streamlit: confirm data/processed/scoring_features_latest.parquet exists. If deleted locally, restore it from git or rerun notebook 04.
3. Missing global feature importance chart in Streamlit: confirm reports/permutation_importance.csv exists, or rerun notebook 06.
4. Slow notebook execution on large activity table: ensure cleaned parquet files in data/processed/ are reused by notebooks 03 through 07 instead of re-reading raw JSON files.
5. Package version mismatches: verify LightGBM, SHAP, scikit-learn, pandas, and Streamlit meet the minimum versions pinned in requirements.txt.
