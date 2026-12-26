"""Feature groups, ordinal category orders and target encoding (architecture.md 3.2)."""

import numpy as np
import pandas as pd

from group_project import config

# Columns removed from the classification feature matrix:
# identifier (no signal), survey_date (projection only, temporal-leakage risk),
# and the target itself.
DROPPED_COLUMNS = (config.ID_COLUMN, config.DATE_COLUMN, config.TARGET_COLUMN)

NUMERIC_COLUMNS = (
    "age",
    "years_experience",
    "ai_tools_used_count",
    "job_ai_replaceability_score",
    "perceived_ai_threat_level",
    "ai_anxiety_score",
    "reskilling_hours_per_month",
    "social_media_ai_news_hours_per_week",
    "sleep_hours_avg",
    "stress_level",
    "burnout_score",
    "job_satisfaction",
    "job_security_confidence",
)

# Natural order per architecture.md 3.2: integer codes, not one-hot.
ORDINAL_CATEGORY_ORDER = {
    "income_bracket": ["Low", "Lower-Middle", "Middle", "Upper-Middle", "High"],
    "education_level": [
        "High School",
        "Vocational/Diploma",
        "Bachelor's",
        "Master's",
        "PhD",
    ],
    "ai_exposure_at_work": ["Low", "Medium", "High"],
}
ORDINAL_COLUMNS = tuple(ORDINAL_CATEGORY_ORDER)

# reskilling_platform is included here: NaN and the literal "None" both mean
# "no platform used" and are merged into one explicit category by the
# preprocessor (see preprocessing.normalize_nominal).
NOMINAL_COLUMNS = (
    "gender",
    "country",
    "industry",
    "remote_work_status",
    "reskilling_platform",
    "mental_health_support_access",
    "coping_mechanism",
    "open_to_ai_collaboration",
)

# Weak statistical associations flagged by the proxy audit (architecture.md 2.3);
# kept as features, but drop-ablated in experiment E10.
PROXY_COLUMNS = ("coping_mechanism", "open_to_ai_collaboration")

FEATURE_COLUMNS = NUMERIC_COLUMNS + ORDINAL_COLUMNS + NOMINAL_COLUMNS


def feature_columns(exclude_proxies: bool = False) -> list[str]:
    """Classification feature columns, optionally without the proxy-audit columns."""
    excluded = set(PROXY_COLUMNS) if exclude_proxies else set()
    return [c for c in FEATURE_COLUMNS if c not in excluded]


def binarize_target(y: pd.Series) -> np.ndarray:
    """Yes -> 1, No -> 0. Anything else is a schema error."""
    mapped = y.map({config.POSITIVE_LABEL: 1, "No": 0})
    if mapped.isna().any():
        unknown = sorted(set(y[mapped.isna()].unique()))
        raise ValueError(f"Unexpected target values: {unknown}")
    return mapped.to_numpy(dtype=int)
