"""Model pipelines, grouped cross-validation, tuning, thresholding, and evaluation."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import MODEL_DIR, RANDOM_SEED
from .features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Create a leak-free preprocessing ColumnTransformer fitted on training data only."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_candidate_pipelines(random_state: int = RANDOM_SEED) -> dict[str, Pipeline]:
    """Return baseline and candidate classification pipelines."""
    one_feat_pre = ColumnTransformer(
        transformers=[
            (
                "recency",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                ["days_since_last_activity"],
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return {
        "Majority class baseline": Pipeline(
            [
                ("pre", build_preprocessor(scale_numeric=False)),
                ("clf", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "One-feature recency rule": Pipeline(
            [
                ("pre", one_feat_pre),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Logistic regression": Pipeline(
            [
                ("pre", build_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random forest": Pipeline(
            [
                ("pre", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=14,
                        min_samples_leaf=20,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Histogram gradient boosting": Pipeline(
            [
                ("pre", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=250,
                        learning_rate=0.05,
                        max_leaf_nodes=31,
                        min_samples_leaf=30,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "LightGBM": Pipeline(
            [
                ("pre", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=300,
                        learning_rate=0.05,
                        num_leaves=31,
                        min_child_samples=30,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                        verbosity=-1,
                    ),
                ),
            ]
        ),
    }


def top_k_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fraction: float,
) -> tuple[float, float]:
    """Compute precision and recall in the top fraction of ranked predictions."""
    n = len(y_true)
    k = max(1, int(np.ceil(n * fraction)))
    order = np.argsort(-y_prob, kind="mergesort")
    top_idx = order[:k]
    tp = int(y_true[top_idx].sum())
    total_pos = int(y_true.sum())
    prec = tp / k
    rec = tp / total_pos if total_pos > 0 else 0.0
    return float(prec), float(rec)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute full evaluation suite at a fixed probability threshold."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    p10, r10 = top_k_metrics(y_true_arr, y_prob_arr, 0.10)
    p20, r20 = top_k_metrics(y_true_arr, y_prob_arr, 0.20)
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true_arr, y_pred, beta=2.0, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_prob_arr)),
        "pr_auc": float(average_precision_score(y_true_arr, y_prob_arr)),
        "brier_score": float(brier_score_loss(y_true_arr, y_prob_arr)),
        "precision_top_10pct": p10,
        "recall_top_10pct": r10,
        "precision_top_20pct": p20,
        "recall_top_20pct": r20,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n_samples": int(len(y_true_arr)),
        "n_positives": int(y_true_arr.sum()),
        "positive_rate": float(y_true_arr.mean()),
    }


def cross_validate_oof(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run StratifiedGroupKFold cross-validation and return out-of-fold probabilities and metrics."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    oof_probs = np.zeros(len(y), dtype=float)
    fold_ap: list[float] = []
    fold_roc: list[float] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for train_idx, val_idx in sgkf.split(X, y, groups):
            # Confirm zero learner overlap across train and validation fold
            if set(groups[train_idx]).intersection(set(groups[val_idx])):
                raise RuntimeError("Learner leakage detected across cross-validation folds.")
            from sklearn.base import clone

            est = clone(pipeline)
            est.fit(X.iloc[train_idx], y[train_idx])
            probs = est.predict_proba(X.iloc[val_idx])[:, 1]
            oof_probs[val_idx] = probs
            fold_ap.append(float(average_precision_score(y[val_idx], probs)))
            fold_roc.append(float(roc_auc_score(y[val_idx], probs)))

    metrics = compute_classification_metrics(y, oof_probs, threshold=0.5)
    metrics["cv_pr_auc_mean"] = float(np.mean(fold_ap))
    metrics["cv_pr_auc_std"] = float(np.std(fold_ap))
    metrics["cv_roc_auc_mean"] = float(np.mean(fold_roc))
    metrics["cv_roc_auc_std"] = float(np.std(fold_roc))
    return oof_probs, metrics


def tune_pipeline(
    pipeline: Pipeline,
    param_distributions: dict[str, list[Any]],
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_iter: int = 18,
    n_splits: int = 5,
    random_state: int = RANDOM_SEED,
) -> RandomizedSearchCV:
    """Tune a candidate pipeline via RandomizedSearchCV on StratifiedGroupKFold using average precision."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="average_precision",
        cv=sgkf,
        random_state=random_state,
        n_jobs=-1,
        refit=True,
        return_train_score=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X, y, groups=groups)
    return search


def select_threshold_and_bands(
    y_true: np.ndarray,
    oof_probs: np.ndarray,
    beta: float = 2.0,
    high_risk_top_fraction: float = 0.10,
) -> dict[str, Any]:
    """Select decision threshold (max F-beta) and risk band cut-offs solely from OOF training scores."""
    grid = np.linspace(0.05, 0.85, 161)
    best_thr = 0.5
    best_score = -1.0
    for thr in grid:
        pred = (oof_probs >= thr).astype(int)
        score = fbeta_score(y_true, pred, beta=beta, zero_division=0)
        if score > best_score:
            best_score = float(score)
            best_thr = float(thr)

    high_cutoff = float(np.quantile(oof_probs, 1.0 - high_risk_top_fraction))
    medium_cutoff = best_thr
    if high_cutoff <= medium_cutoff:
        high_cutoff = float(min(0.95, medium_cutoff + 0.15))

    return {
        "decision_threshold": round(best_thr, 4),
        "threshold_rule": f"Maximum F{beta:.0f} score on 5-fold out-of-fold training predictions",
        "oof_best_fbeta": round(best_score, 4),
        "medium_risk_min_prob": round(medium_cutoff, 4),
        "high_risk_min_prob": round(high_cutoff, 4),
        "band_rule": (
            f"High: top {int(high_risk_top_fraction * 100)}% of out-of-fold scores "
            f"(probability >= {high_cutoff:.4f}); Medium: decision threshold to High cut-off "
            f"({medium_cutoff:.4f} to {high_cutoff:.4f}); Low: below decision threshold (< {medium_cutoff:.4f})"
        ),
    }


def assign_risk_bands(
    probs: np.ndarray | pd.Series,
    thresholds: dict[str, Any],
) -> pd.Series:
    """Assign High, Medium, or Low risk band from saved probability cut-offs."""
    med = float(thresholds["medium_risk_min_prob"])
    high = float(thresholds["high_risk_min_prob"])
    arr = np.asarray(probs, dtype=float)
    labels = np.where(arr >= high, "High", np.where(arr >= med, "Medium", "Low"))
    return pd.Series(labels, dtype="object")


def risk_band_summary(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: dict[str, Any],
) -> pd.DataFrame:
    """Compute enrolment counts, share of cohort, and observed dropout rate per risk band."""
    bands = assign_risk_bands(y_prob, thresholds)
    df = pd.DataFrame({"risk_band": bands, "target": y_true, "prob": y_prob})
    order = ["High", "Medium", "Low"]
    rows = []
    total_n = len(df)
    total_pos = int(df["target"].sum())
    for band in order:
        sub = df[df["risk_band"] == band]
        n = len(sub)
        pos = int(sub["target"].sum())
        rows.append(
            {
                "risk_band": band,
                "enrolments": int(n),
                "share_of_enrolments": float(n / total_n) if total_n else 0.0,
                "observed_dropouts": pos,
                "observed_dropout_rate": float(pos / n) if n else 0.0,
                "share_of_all_dropouts": float(pos / total_pos) if total_pos else 0.0,
                "mean_predicted_prob": float(sub["prob"].mean()) if n else 0.0,
            }
        )
    return pd.DataFrame(rows)


def compute_subgroup_metrics(
    df: pd.DataFrame,
    group_col: str,
    y_prob: np.ndarray,
    threshold: float,
    category_order: list[str] | None = None,
) -> pd.DataFrame:
    """Compute held-out test metrics broken down by a subgroup column."""
    work = df[[group_col, "target_dropout"]].copy()
    work["prob"] = y_prob
    cats = category_order if category_order is not None else sorted(work[group_col].dropna().unique())
    rows = []
    for cat in cats:
        sub = work[work[group_col] == cat]
        if len(sub) == 0:
            continue
        m = compute_classification_metrics(
            sub["target_dropout"].to_numpy(),
            sub["prob"].to_numpy(),
            threshold=threshold,
        )
        m["subgroup_column"] = group_col
        m["subgroup_value"] = cat
        rows.append(m)
    return pd.DataFrame(rows)


def compute_permutation_importance_df(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    n_repeats: int = 8,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Compute permutation importance (average precision drop) on the held-out test set."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = permutation_importance(
            pipeline,
            X_test,
            y_test,
            scoring="average_precision",
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=-1,
        )
    imp = pd.DataFrame(
        {
            "feature": list(X_test.columns),
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False, kind="mergesort")
    return imp.reset_index(drop=True)


def save_model_artifacts(
    pipeline: Pipeline,
    thresholds: dict[str, Any],
    feature_list: list[str] = FEATURE_COLUMNS,
    model_dir: Path = MODEL_DIR,
) -> None:
    """Persist fitted pipeline, feature list, and threshold config."""
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_dir / "dropout_model.joblib", compress=3)
    with open(model_dir / "feature_list.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "numeric_features": NUMERIC_FEATURES,
                "categorical_features": CATEGORICAL_FEATURES,
                "all_features": list(feature_list),
            },
            f,
            indent=2,
        )
    with open(model_dir / "thresholds.json", "w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2)


def save_evaluation_summary(summary: dict[str, Any], model_dir: Path = MODEL_DIR) -> None:
    """Write held-out evaluation summary JSON to model/evaluation_summary.json."""
    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def load_model_artifacts(
    model_dir: Path = MODEL_DIR,
) -> tuple[Pipeline, dict[str, Any], list[str]]:
    """Load saved pipeline, thresholds, and feature list."""
    pipeline = joblib.load(model_dir / "dropout_model.joblib")
    with open(model_dir / "thresholds.json", "r", encoding="utf-8") as f:
        thresholds = json.load(f)
    with open(model_dir / "feature_list.json", "r", encoding="utf-8") as f:
        feat_info = json.load(f)
    return pipeline, thresholds, feat_info["all_features"]
