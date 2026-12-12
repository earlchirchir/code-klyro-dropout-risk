# Code Klyro: learner dropout risk model

Supervised early-warning model and local mentor prioritisation dashboard estimating each active learner's probability of dropping out (21 or more days without activity while the pathway remains incomplete) early enough for mentor intervention.

All data used in this project is simulated EdTech platform data (snapshot date 1 November 2026, UTC). Raw JSON archives and interim CSV exports are excluded from version control; to rebuild the full pipeline from scratch, place the archive named Code Klyro.zip inside data/raw/. Notebook 06 and the Streamlit app run directly from a fresh clone because the trained model, thresholds, evaluation reports, held-out test feature table, and pseudonymised latest scoring feature table are tracked in git, whereas the other notebooks require the raw zip.

## Headline held-out test results (10 October 2026 snapshot)

Evaluated once on 25,114 eligible out-of-time enrolments (3,105 dropouts, 12.36 percent positive rate) using the tuned unweighted LightGBM pipeline and cut-offs locked from 5-fold learner-grouped training cross-validation.

| Metric | Value |
| --- | --- |
| Decision threshold (OOF max F2) | 0.1300 |
| ROC-AUC | 0.9444 |
| PR-AUC (average precision) | 0.8248 |
| Brier score | 0.0447 |
| Accuracy | 0.8962 |
| Precision | 0.5548 |
| Recall | 0.8122 |
| F1 score | 0.6593 |
| F2 score | 0.7433 |
| Top-10% precision / recall | 0.8296 / 0.6712 |
| Top-20% precision / recall | 0.5132 / 0.8303 |
| Forward label agreement with supplied flag | 99.47% |

### Held-out test risk bands

| Risk band | Probability rule | Enrolments | Share of cohort | Observed dropouts | Observed dropout rate | Mean predicted probability | Share of all dropouts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| High | >= 0.3822 | 2,474 | 9.85% | 2,077 | 83.95% | 81.35% | 66.89% |
| Medium | 0.1300 to 0.3822 | 2,072 | 8.25% | 445 | 21.48% | 21.43% | 14.33% |
| Low | < 0.1300 | 20,568 | 81.90% | 583 | 2.83% | 2.78% | 18.78% |

## Notebook workflow

Run notebooks top to bottom in order from the repository root:

1. notebooks/01_data_extraction.ipynb: Unpacks the raw simulated JSON archive, verifies row counts and foreign keys across all 17 tables, and exports CSV copies for teammates.
2. notebooks/02_data_cleaning.ipynb: Cleans the 12 modelling tables independently, removes duplicate activity rows, standardises labels, caps extreme duration outliers, drops personal identifiers, and writes docs/data_quality_log.csv.
3. notebooks/03_eda.ipynb: Analyses enrolment status mix, dropout by pathway, learner type, channel, and month, module drop-off, inactivity gaps, and rebuilt label agreement (99.76 percent, 132 slowed active exceptions).
4. notebooks/04_feature_engineering.ipynb: Builds leak-free snapshot feature tables (pooled training, held-out test, and latest scoring) with 52 features and runs temporal leakage and privacy checks.
5. notebooks/05_modelling.ipynb: Compares six baselines and model families with 5-fold learner-grouped cross-validation, tunes LightGBM, compares weighted versus unweighted training, locks the F2 threshold and risk bands, and saves model artefacts.
6. notebooks/06_validation.ipynb: Scores the held-out test snapshot once, generates ROC, PR, calibration, and confusion matrix plots, computes permutation importance, subgroup metrics, and TreeSHAP explanations, and exports the ranked test list.
7. notebooks/07_deployment_and_monitoring.ipynb: Scores the 1 November 2026 active enrolments, computes PSI drift baselines, and documents the refresh and monitoring plan.
8. notebooks/appendix_dropout_window_sensitivity.ipynb: Repeats label generation and modelling for 14-day and 30-day inactivity windows to justify retaining the 21-day main definition.

## Setup and local execution

Install dependencies in a Python 3.14 environment from the repository root:

```
pip install -r requirements.txt
```

To rebuild all data, features, models, and reports from raw simulated data:

1. Place Code Klyro.zip into data/raw/.
2. Execute notebooks/01_data_extraction.ipynb through notebooks/appendix_dropout_window_sensitivity.ipynb in sequence.

To launch the local Streamlit dashboard (local run only; do not deploy publicly):

```
streamlit run app/streamlit_app.py
```

To enable the optional local password gate, copy .streamlit/secrets.toml.example to .streamlit/secrets.toml and set app_password. Keep .streamlit/secrets.toml untracked.

## Documentation and reports

- [Decision log](docs/decision_log.md)
- [Model card](docs/model_card.md)
- [Data dictionary](docs/data_dictionary.md)
- [Data quality log](docs/data_quality_log.csv)
- [Operations runbook](docs/runbook.md)
- [Numbers to know](deliverables/numbers_to_know.md)
- [Held-out ranked at-risk learners](reports/at_risk_learners_test.csv)
- [Held-out test metrics](reports/test_metrics.csv)
- [Held-out risk bands](reports/test_risk_bands.csv)
- [Permutation feature importance](reports/permutation_importance.csv)
- [Subgroup metrics](reports/subgroup_metrics.csv)
- [Window sensitivity comparison](reports/window_sensitivity_comparison.csv)
