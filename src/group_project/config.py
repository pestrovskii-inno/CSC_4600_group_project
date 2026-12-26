"""Central paths, seeds and constants. Single source of truth for the pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW = DATA_DIR / "raw" / "ai_job_displacement_anxiety_dataset.csv"
DATA_PREPARED = DATA_DIR / "prepared"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

SEED = 42
TEST_SIZE = 0.2
CV_SPLITS = 5

TARGET_COLUMN = "likely_to_switch_career_next_2yrs"
POSITIVE_LABEL = "Yes"
ID_COLUMN = "respondent_id"
DATE_COLUMN = "survey_date"

# n_negative / n_positive on the raw data (3599 / 401); used by XGBoost's
# scale_pos_weight in place of class_weight, which it does not support.
SCALE_POS_WEIGHT = 3599.0 / 401.0

# Projection constants (architecture.md section 5).
BACKTEST_FORECAST_HORIZON = 4
BACKTEST_LAST_WEEKS = 8
FORECAST_HORIZON = 8
CONFIDENCE_LEVELS = (0.80, 0.95)

EXPERIMENT_LOG_COLUMNS = [
    "exp_id",
    "change",
    "cv_pr_auc_mean",
    "cv_pr_auc_std",
    "cv_f1",
    "train_time_s",
    "kept",
    "notes",
]
