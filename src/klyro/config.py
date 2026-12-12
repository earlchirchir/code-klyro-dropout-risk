"""Project paths and modelling constants resolved relative to the repository root."""

from pathlib import Path


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository root by walking upwards from start."""
    current = (start or Path(__file__).resolve()).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "src" / "klyro").is_dir():
            return candidate
    return Path(__file__).resolve().parents[2]


PROJECT_ROOT = find_project_root()

DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
RAW_ZIP_PATH = DATA_RAW_DIR / "Code Klyro.zip"
RAW_EXTRACTED_DIR = DATA_RAW_DIR / "code_klyro_sample_data"
DATA_INTERIM_DIR = DATA_DIR / "interim"
DATA_PROCESSED_DIR = DATA_DIR / "processed"

MODEL_DIR = PROJECT_ROOT / "model"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"
DELIVERABLES_DIR = PROJECT_ROOT / "deliverables"

LATEST_SCORING_PARQUET = DATA_PROCESSED_DIR / "scoring_features_latest.parquet"
LATEST_SCORING_CSV_GZ = DATA_PROCESSED_DIR / "scoring_features_latest.csv.gz"

RANDOM_SEED = 42
DATA_SNAPSHOT_DATE = "2026-11-01"
DROPOUT_WINDOW_DAYS = 21
TRAIN_SNAPSHOTS = ("2026-08-29", "2026-09-19")
TEST_SNAPSHOT = "2026-10-10"
SCORING_SNAPSHOT = "2026-11-01"

MODELLING_TABLES = (
    "Learners",
    "Enrollments",
    "Learner_Activity",
    "Module_Progress",
    "Assessments",
    "Projects",
    "Mentorship_Sessions",
    "Pathways",
    "Modules",
    "Cohorts",
    "Organizations",
    "Mentors",
)

ORG_PM_TABLES = (
    "Onboarding_Tasks",
    "Stakeholders",
    "Stakeholder_Concerns",
    "Communication_Plan",
    "Risk_Register",
)

ALL_TABLES = MODELLING_TABLES + ORG_PM_TABLES
