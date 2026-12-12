"""Data extraction, loading, CSV export, and referential integrity checks."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import (
    ALL_TABLES,
    DATA_INTERIM_DIR,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    MODELLING_TABLES,
    RAW_EXTRACTED_DIR,
    RAW_ZIP_PATH,
)


def extract_raw_zip(
    zip_path: Path = RAW_ZIP_PATH,
    dest_dir: Path = DATA_RAW_DIR,
    force: bool = False,
) -> Path:
    """Extract the raw dataset zip archive if not already unpacked."""
    if RAW_EXTRACTED_DIR.exists() and not force:
        json_files = list(RAW_EXTRACTED_DIR.glob("*.json"))
        if len(json_files) == len(ALL_TABLES):
            return RAW_EXTRACTED_DIR
    if not zip_path.exists():
        raise FileNotFoundError(f"Expected raw dataset archive at {zip_path}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    return RAW_EXTRACTED_DIR


def load_raw_table(
    table_name: str,
    extracted_dir: Path = RAW_EXTRACTED_DIR,
) -> pd.DataFrame:
    """Load a single raw JSON table directly into a DataFrame."""
    path = extracted_dir / f"{table_name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing raw JSON table: {path}")
    return pd.read_json(path)


def load_all_raw_tables(
    tables: Iterable[str] = ALL_TABLES,
    extracted_dir: Path = RAW_EXTRACTED_DIR,
) -> dict[str, pd.DataFrame]:
    """Load all requested raw JSON tables into a dictionary."""
    return {name: load_raw_table(name, extracted_dir) for name in tables}


def export_tables_to_csv(
    tables_dict: dict[str, pd.DataFrame],
    out_dir: Path = DATA_INTERIM_DIR,
) -> pd.DataFrame:
    """Export every raw table to CSV for non-coding teammates and return a summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for name, df in tables_dict.items():
        csv_path = out_dir / f"{name}.csv"
        df.to_csv(csv_path, index=False)
        records.append(
            {
                "table_name": name,
                "rows": int(len(df)),
                "columns": int(df.shape[1]),
                "category": "modelling" if name in MODELLING_TABLES else "org_pm",
            }
        )
    return pd.DataFrame(records)


def save_cleaned_tables(
    tables_dict: dict[str, pd.DataFrame],
    out_dir: Path = DATA_PROCESSED_DIR,
) -> None:
    """Persist cleaned modelling tables as parquet files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables_dict.items():
        df.to_parquet(out_dir / f"clean_{name}.parquet", index=False)


def load_cleaned_tables(
    tables: Iterable[str] = MODELLING_TABLES,
    in_dir: Path = DATA_PROCESSED_DIR,
) -> dict[str, pd.DataFrame]:
    """Load cleaned modelling tables from parquet files."""
    loaded = {}
    for name in tables:
        path = in_dir / f"clean_{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing cleaned table: {path}")
        loaded[name] = pd.read_parquet(path)
    return loaded


def check_referential_integrity(tables_dict: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Verify foreign keys across all learner-level and reference tables."""
    checks = [
        ("Learners", "cohort_id", "Cohorts", "cohort_id"),
        ("Learners", "org_id", "Organizations", "org_id"),
        ("Cohorts", "org_id", "Organizations", "org_id"),
        ("Cohorts", "pathway_id", "Pathways", "pathway_id"),
        ("Enrollments", "learner_id", "Learners", "learner_id"),
        ("Enrollments", "pathway_id", "Pathways", "pathway_id"),
        ("Module_Progress", "enrollment_id", "Enrollments", "enrollment_id"),
        ("Module_Progress", "module_id", "Modules", "module_id"),
        ("Modules", "pathway_id", "Pathways", "pathway_id"),
        ("Learner_Activity", "learner_id", "Learners", "learner_id"),
        ("Learner_Activity", "module_id", "Modules", "module_id"),
        ("Assessments", "learner_id", "Learners", "learner_id"),
        ("Assessments", "module_id", "Modules", "module_id"),
        ("Projects", "learner_id", "Learners", "learner_id"),
        ("Projects", "module_id", "Modules", "module_id"),
        ("Mentorship_Sessions", "learner_id", "Learners", "learner_id"),
        ("Mentorship_Sessions", "mentor_id", "Mentors", "mentor_id"),
    ]
    rows = []
    for child_tbl, child_col, parent_tbl, parent_col in checks:
        child_keys = tables_dict[child_tbl][child_col].dropna()
        parent_keys = set(tables_dict[parent_tbl][parent_col].dropna().unique())
        orphans = int((~child_keys.isin(parent_keys)).sum())
        rows.append(
            {
                "child_table": child_tbl,
                "child_key": child_col,
                "parent_table": parent_tbl,
                "parent_key": parent_col,
                "non_null_keys": int(len(child_keys)),
                "null_keys": int(tables_dict[child_tbl][child_col].isna().sum()),
                "orphan_keys": orphans,
                "status": "pass" if orphans == 0 else "fail",
            }
        )
    return pd.DataFrame(rows)
