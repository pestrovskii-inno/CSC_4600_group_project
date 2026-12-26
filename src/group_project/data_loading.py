"""Raw CSV loading with schema validation, and the prepared-split artifacts."""

import json

import pandas as pd

from group_project import config, features

RAW_COLUMNS = (
    config.ID_COLUMN,
    "age",
    "gender",
    "country",
    "education_level",
    "years_experience",
    "industry",
    "remote_work_status",
    "income_bracket",
    "ai_exposure_at_work",
    "ai_tools_used_count",
    "job_ai_replaceability_score",
    "perceived_ai_threat_level",
    "ai_anxiety_score",
    "reskilling_hours_per_month",
    "reskilling_platform",
    "social_media_ai_news_hours_per_week",
    "sleep_hours_avg",
    "stress_level",
    "burnout_score",
    "job_satisfaction",
    "job_security_confidence",
    "mental_health_support_access",
    "coping_mechanism",
    "open_to_ai_collaboration",
    config.TARGET_COLUMN,
    config.DATE_COLUMN,
)


def load_raw(path=config.DATA_RAW) -> pd.DataFrame:
    """Load the raw survey CSV and validate the 27-column schema."""
    df = pd.read_csv(path)
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in RAW_COLUMNS]
    if missing or extra:
        raise ValueError(f"Schema mismatch. missing={missing}, extra={extra}")
    df[config.DATE_COLUMN] = pd.to_datetime(df[config.DATE_COLUMN])
    return df


def data_quality_report(df: pd.DataFrame) -> dict:
    """Measured data-quality facts for the report (architecture.md section 2)."""
    target = df[config.TARGET_COLUMN]
    weekly = weekly_bucket(df)
    weekly_counts = weekly["week"].value_counts()
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_missing_by_column": {c: int(n) for c, n in df.isna().sum().items() if n > 0},
        "n_duplicate_ids": int(df[config.ID_COLUMN].duplicated().sum()),
        "n_duplicate_rows": int(df.drop(columns=[config.ID_COLUMN]).duplicated().sum()),
        "target_counts": {k: int(v) for k, v in target.value_counts().items()},
        "positive_rate": round(float((target == config.POSITIVE_LABEL).mean()), 4),
        "date_min": str(df[config.DATE_COLUMN].min().date()),
        "date_max": str(df[config.DATE_COLUMN].max().date()),
        "n_weeks": int(weekly["week"].nunique()),
        "min_weekly_responses": int(weekly_counts.min()),
        "max_weekly_responses": int(weekly_counts.max()),
    }


def weekly_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """Assign each response to its ISO week (Monday-anchored bucket)."""
    dates = df[config.DATE_COLUMN]
    week_start = dates - pd.to_timedelta(dates.dt.day_of_week, unit="D")
    return df.assign(week=week_start)


def split_train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 80/20 split on the raw target (architecture.md 3.1)."""
    from sklearn.model_selection import train_test_split

    train, test = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        random_state=config.SEED,
        stratify=df[config.TARGET_COLUMN],
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def load_prepared(split: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load a prepared split; returns (features, string target)."""
    df = pd.read_parquet(config.DATA_PREPARED / f"{split}.parquet")
    return df[features.feature_columns()], df[config.TARGET_COLUMN]


def write_json(path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
