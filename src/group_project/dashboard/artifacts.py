"""Cached artifact access for the dashboard.

Everything the dashboard shows comes from models/ and reports/ (plus the raw
CSV for descriptive views); pipelines are loaded fitted, never re-fitted.
"""

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from group_project import config, data_loading, features


@st.cache_data(show_spinner="Loading raw survey data")
def load_raw_data() -> pd.DataFrame:
    return data_loading.load_raw()


@st.cache_data(show_spinner="Loading holdout population")
def load_holdout_population() -> pd.DataFrame:
    """The 800-row holdout part, rebuilt deterministically from the raw CSV.

    data/prepared/ is a regenerable pipeline output and not a dashboard input;
    the stratified 80/20 split (seed 42) reproduces exactly the rows the
    scenario artifact was computed on.
    """
    _, test = data_loading.split_train_test(load_raw_data())
    return test


@st.cache_data
def load_report_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(config.REPORTS_DIR / name)


@st.cache_data
def load_report_json(name: str) -> dict:
    return json.loads((config.REPORTS_DIR / name).read_text())


@st.cache_data
def load_model_metadata(which: str) -> dict:
    return json.loads((config.MODELS_DIR / f"{which}_metadata.json").read_text())


@st.cache_resource(show_spinner="Loading fitted pipeline")
def load_pipeline(which: str):
    return joblib.load(config.MODELS_DIR / f"{which}_pipeline.joblib")


FEATURE_LABELS = {
    "age": "Age",
    "years_experience": "Years of experience",
    "ai_tools_used_count": "AI tools used (count)",
    "job_ai_replaceability_score": "Job AI replaceability score",
    "perceived_ai_threat_level": "Perceived AI threat level",
    "ai_anxiety_score": "AI anxiety score",
    "reskilling_hours_per_month": "Reskilling hours / month",
    "social_media_ai_news_hours_per_week": "AI-news social media hours / week",
    "sleep_hours_avg": "Average sleep hours",
    "stress_level": "Stress level",
    "burnout_score": "Burnout score",
    "job_satisfaction": "Job satisfaction",
    "job_security_confidence": "Job security confidence",
    "income_bracket": "Income bracket",
    "education_level": "Education level",
    "ai_exposure_at_work": "AI exposure at work",
    "gender": "Gender",
    "country": "Country",
    "industry": "Industry",
    "remote_work_status": "Remote work status",
    "reskilling_platform": "Reskilling platform",
    "mental_health_support_access": "Mental-health support access",
    "coping_mechanism": "Coping mechanism",
    "open_to_ai_collaboration": "Open to AI collaboration",
}


def friendly_feature_name(transformed_name: str) -> str:
    """Human label for a preprocessor output name like nominal__country_India."""
    _, _, name = transformed_name.partition("__")
    for column in features.NOMINAL_COLUMNS:
        if name == column or name.startswith(f"{column}_"):
            value = name[len(column) + 1 :]
            return f"{FEATURE_LABELS.get(column, column)} = {value}"
    return FEATURE_LABELS.get(name, name)


def calibrated_probability(raw_proba):
    """Map raw model probabilities through the out-of-fold reliability curve.

    reports/calibration.json stores the final model's OOF reliability curve
    (quantile bins of raw score vs observed positive fraction); interpolating
    it is the artifact-derived calibration applied here. The Platt sigmoid was
    the recalibration selected during the experiments (CV Brier 0.0797 vs
    0.1770 raw); the saved artifact is a plain pipeline, so the curve is the
    one calibration mapping that ships with the reports.
    """
    curve = load_report_json("calibration.json")
    scores = np.asarray(curve["bin_mean_predicted"], dtype=float)
    observed = np.asarray(curve["bin_fraction_positive"], dtype=float)
    return np.interp(raw_proba, scores, observed)


def shap_contributions(pipeline, row: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Signed SHAP contributions of one profile, uncalibrated score space.

    Returns a frame (feature, label, contribution) sorted by absolute
    contribution, plus the base (expected) score. Contributions are in the
    model's raw margin space (log-odds), not the calibrated probability.
    """
    import shap

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    transformed = preprocessor.transform(row)
    names = list(preprocessor.get_feature_names_out())
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(transformed)
    base = explainer.expected_value
    if isinstance(values, list):  # per-class list (RandomForest)
        values, base = values[1], np.ravel(base)[1]
    values = np.asarray(values)
    if values.ndim == 3:  # (n_samples, n_features, n_classes)
        values, base = values[:, :, 1], np.ravel(base)[-1]
    base = float(np.ravel(base)[0])
    frame = pd.DataFrame(
        {
            "feature": names,
            "label": [friendly_feature_name(n) for n in names],
            "contribution": values[0],
        }
    )
    frame = frame.reindex(
        frame["contribution"].abs().sort_values(ascending=False).index
    ).reset_index(drop=True)
    return frame, base
