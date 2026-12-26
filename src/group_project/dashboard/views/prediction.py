"""Prediction view (architecture.md 6.1): risk calculator with calibrated
P(switch) and a SHAP why-breakdown, global feature importance, segment risk
table, model selector (baseline vs final).

Model scores come from the fitted pipelines in models/; the calibrated value
maps the raw score through the OOF reliability curve in reports/calibration.json.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from group_project import config, features
from group_project.dashboard import artifacts

MAIN_COLOR = "#4c78a8"
RISK_COLOR = "#e45756"
BENCH_COLOR = "#9ca3af"

MODEL_LABELS = {
    "final": "Final — Optuna-tuned XGBoost",
    "baseline": "Baseline — random forest",
}


def render(df: pd.DataFrame) -> None:
    st.title("Prediction — career-switch risk calculator")
    which = st.radio(
        "Model",
        ("final", "baseline"),
        format_func=MODEL_LABELS.__getitem__,
        horizontal=True,
    )
    pipeline = artifacts.load_pipeline(which)
    metadata = artifacts.load_model_metadata(which)
    raw = artifacts.load_raw_data()
    threshold = float(metadata["threshold"])
    _model_caption(which, metadata, threshold)

    defaults = _form_defaults(raw)
    profile = _calculator_form(raw, defaults)
    if profile is None:
        return
    row = pd.DataFrame([profile], columns=features.feature_columns())
    proba = float(pipeline.predict_proba(row)[0, 1])

    st.subheader("Result")
    result = st.columns(3)
    result[0].metric("Raw model score P(switch)", f"{proba:.3f}", border=True)
    if which == "final":
        calibrated = float(artifacts.calibrated_probability(proba))
        result[1].metric(
            "Calibrated P(switch)",
            f"{calibrated:.3f}",
            help="Raw score mapped through the out-of-fold reliability curve "
            "in reports/calibration.json. Sigmoid (Platt) recalibration was "
            "selected during the experiments: CV Brier 0.0797 calibrated vs "
            "0.1770 raw.",
            border=True,
        )
        result[2].metric(
            "Decision at tuned threshold",
            "at risk" if proba >= threshold else "below threshold",
            f"threshold {threshold:.4f} applies to the raw score",
            delta_color="inverse",
            border=True,
        )
        st.progress(
            min(calibrated, 1.0), text=f"calibrated P(switch): {calibrated:.1%}"
        )
    else:
        result[1].metric(
            "Decision at tuned threshold",
            "at risk" if proba >= threshold else "below threshold",
            f"threshold {threshold:.4f} (raw score)",
            delta_color="inverse",
            border=True,
        )
        result[2].metric(
            "Calibration",
            "not applied",
            "the baseline artifact ships without a reliability curve",
            border=True,
        )
        st.progress(min(proba, 1.0), text=f"raw P(switch): {proba:.1%}")

    st.subheader("Why this score (SHAP)")
    st.caption(
        "Bars show signed SHAP contributions to the uncalibrated model score "
        "(log-odds of the Yes class) — red pushes the score up, blue pulls it "
        "down. The probability above is the calibrated mapping of the final "
        "score; the contributions decompose the score itself."
    )
    frame, base = artifacts.shap_contributions(pipeline, row)
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(
            _shap_watermark_chart(frame.head(12), base), width="stretch"
        )
    with right:
        st.markdown("Top contributions in context")
        st.dataframe(
            _profile_context(frame.head(8), profile, raw),
            hide_index=True,
            width="stretch",
        )

    if which == "final":
        st.subheader("Global feature importance (final model)")
        top_global, _importance = st.columns([3, 2])
        with top_global:
            st.plotly_chart(_global_importance_chart(), width="stretch")
        with _importance:
            _calibration_panel(raw)
    else:
        st.caption(
            "Global SHAP and permutation-importance artifacts are computed for "
            "the final model only; select it to see them."
        )

    st.subheader("Observed switch risk by segment")
    st.caption("Descriptive Yes-rates in the filtered survey population.")
    industry_table, income_table = st.columns(2)
    industry_table.dataframe(
        _segment_frame(df, "industry"), hide_index=True, width="stretch"
    )
    income_table.dataframe(
        _segment_frame(df, "income_bracket"), hide_index=True, width="stretch"
    )

    st.info(
        "Honest limits: the PR-AUC target of 0.35 was not reached (holdout "
        "PR-AUC 0.285, F1 0.348 at the tuned threshold, ROC-AUC 0.814). Treat "
        "the score as a weak screening signal, not a verdict, and remember the "
        "underlying data is synthetic."
    )


def _model_caption(which: str, metadata: dict, threshold: float) -> None:
    cv = metadata["cv"]
    if which == "final":
        holdout = artifacts.load_report_json("metrics.json")["holdout"]
        calibration = metadata["calibration"]
        st.caption(
            f"CV PR-AUC {cv['cv_pr_auc_mean']:.4f} ± {cv['cv_pr_auc_std']:.4f} "
            f"(5-fold) · holdout PR-AUC {holdout['pr_auc']:.4f} · "
            f"ROC-AUC {holdout['roc_auc']:.3f} · F1 {holdout['f1_at_threshold']:.3f} "
            f"at threshold {threshold:.4f} · {calibration['method']} calibration "
            f"(CV Brier {calibration['cv_brier']:.4f})"
        )
    else:
        st.caption(
            f"CV PR-AUC {cv['cv_pr_auc_mean']:.4f} ± {cv['cv_pr_auc_std']:.4f} "
            f"(5-fold) · F1 {cv['cv_f1']:.3f} · threshold {threshold:.4f} tuned "
            "on out-of-fold probabilities · probabilities are the raw forest "
            "scores (no calibration wrapper in the artifact)"
        )


def _form_defaults(raw: pd.DataFrame) -> dict:
    defaults = {}
    for column in features.NUMERIC_COLUMNS:
        value = float(raw[column].median())
        defaults[column] = int(round(value)) if column in _INTEGER_COLUMNS else value
    for column in features.ORDINAL_COLUMNS + features.NOMINAL_COLUMNS:
        defaults[column] = raw[column].mode().iloc[0]
    return defaults


_INTEGER_COLUMNS = {
    "age",
    "years_experience",
    "ai_tools_used_count",
    "perceived_ai_threat_level",
    "stress_level",
    "job_satisfaction",
    "job_security_confidence",
}


def _calculator_form(raw: pd.DataFrame, defaults: dict):
    """Build the 24-feature profile form; returns the profile dict on submit."""
    bounds = {
        column: (float(raw[column].min()), float(raw[column].max()))
        for column in features.NUMERIC_COLUMNS
    }
    with st.form("risk_calculator", border=True):
        groups = st.columns(4)
        profile = {}
        with groups[0]:
            st.markdown("**Profile**")
            profile["age"] = st.slider("Age", 18, 64, defaults["age"])
            profile["gender"] = st.selectbox("Gender", sorted(raw["gender"].unique()))
            profile["country"] = st.selectbox(
                "Country", sorted(raw["country"].unique())
            )
            profile["education_level"] = st.selectbox(
                "Education level",
                features.ORDINAL_CATEGORY_ORDER["education_level"],
                index=features.ORDINAL_CATEGORY_ORDER["education_level"].index(
                    defaults["education_level"]
                ),
            )
            profile["years_experience"] = st.slider(
                "Years of experience", 0, 40, defaults["years_experience"]
            )
            profile["income_bracket"] = st.selectbox(
                "Income bracket",
                features.ORDINAL_CATEGORY_ORDER["income_bracket"],
                index=features.ORDINAL_CATEGORY_ORDER["income_bracket"].index(
                    defaults["income_bracket"]
                ),
            )
        with groups[1]:
            st.markdown("**Role and AI exposure**")
            profile["industry"] = st.selectbox(
                "Industry", sorted(raw["industry"].unique())
            )
            profile["remote_work_status"] = st.selectbox(
                "Remote work status", sorted(raw["remote_work_status"].unique())
            )
            profile["ai_exposure_at_work"] = st.selectbox(
                "AI exposure at work",
                features.ORDINAL_CATEGORY_ORDER["ai_exposure_at_work"],
                index=features.ORDINAL_CATEGORY_ORDER["ai_exposure_at_work"].index(
                    defaults["ai_exposure_at_work"]
                ),
            )
            profile["ai_tools_used_count"] = st.slider(
                "AI tools used (count)", 0, 9, defaults["ai_tools_used_count"]
            )
            low, high = bounds["job_ai_replaceability_score"]
            profile["job_ai_replaceability_score"] = st.slider(
                "Job AI replaceability score",
                low,
                high,
                defaults["job_ai_replaceability_score"],
                0.5,
            )
            profile["perceived_ai_threat_level"] = st.slider(
                "Perceived AI threat level", 1, 5, defaults["perceived_ai_threat_level"]
            )
        with groups[2]:
            st.markdown("**Well-being**")
            low, high = bounds["ai_anxiety_score"]
            profile["ai_anxiety_score"] = st.slider(
                "AI anxiety score", low, high, defaults["ai_anxiety_score"], 0.1
            )
            profile["stress_level"] = st.slider(
                "Stress level", 1, 9, defaults["stress_level"]
            )
            low, high = bounds["burnout_score"]
            profile["burnout_score"] = st.slider(
                "Burnout score", low, high, defaults["burnout_score"], 0.5
            )
            profile["job_satisfaction"] = st.slider(
                "Job satisfaction", 2, 10, defaults["job_satisfaction"]
            )
            profile["job_security_confidence"] = st.slider(
                "Job security confidence", 1, 10, defaults["job_security_confidence"]
            )
            low, high = bounds["sleep_hours_avg"]
            profile["sleep_hours_avg"] = st.slider(
                "Average sleep hours", low, high, defaults["sleep_hours_avg"], 0.1
            )
            profile["mental_health_support_access"] = st.selectbox(
                "Mental-health support access",
                sorted(raw["mental_health_support_access"].unique()),
            )
        with groups[3]:
            st.markdown("**Behaviour**")
            low, high = bounds["reskilling_hours_per_month"]
            profile["reskilling_hours_per_month"] = st.slider(
                "Reskilling hours / month",
                low,
                high,
                defaults["reskilling_hours_per_month"],
                0.5,
            )
            platform_options = sorted(raw["reskilling_platform"].dropna().unique()) + [
                "None/No platform"
            ]
            profile["reskilling_platform"] = st.selectbox(
                "Reskilling platform", platform_options
            )
            low, high = bounds["social_media_ai_news_hours_per_week"]
            profile["social_media_ai_news_hours_per_week"] = st.slider(
                "AI-news social media hours / week",
                low,
                high,
                defaults["social_media_ai_news_hours_per_week"],
                0.1,
            )
            profile["coping_mechanism"] = st.selectbox(
                "Coping mechanism", sorted(raw["coping_mechanism"].unique())
            )
            profile["open_to_ai_collaboration"] = st.selectbox(
                "Open to AI collaboration",
                sorted(raw["open_to_ai_collaboration"].unique()),
            )
        submitted = st.form_submit_button("Estimate risk", type="primary")
    if not submitted:
        return None
    for column in _INTEGER_COLUMNS:
        profile[column] = int(profile[column])
    return profile


def _shap_watermark_chart(frame: pd.DataFrame, base: float) -> go.Figure:
    chart_frame = frame.iloc[::-1]
    colors = [
        RISK_COLOR if value > 0 else MAIN_COLOR for value in chart_frame["contribution"]
    ]
    figure = go.Figure(
        go.Bar(
            x=chart_frame["contribution"],
            y=chart_frame["label"],
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}: %{x:+.4f}<extra></extra>",
        )
    )
    figure.update_layout(
        title=f"SHAP contributions, base score {base:.3f} (log-odds)",
        xaxis_title="push on model score",
        height=420,
        margin=dict(l=10, r=10, t=40, b=10),
        template="plotly_white",
    )
    return figure


def _profile_context(
    frame: pd.DataFrame, profile: dict, raw: pd.DataFrame
) -> pd.DataFrame:
    """User value vs dataset reference for the largest SHAP contributions."""
    records = []
    for record in frame.itertuples():
        prefix, _, name = record.feature.partition("__")
        if prefix in ("numeric", "ordinal"):
            column = name
            user = profile[column]
            if column in features.NUMERIC_COLUMNS:
                reference = f"dataset mean {raw[column].mean():.1f}"
                user = f"{user:g}"
            else:
                reference = (
                    f"most common: {raw[column].mode().iloc[0]} "
                    f"({(raw[column] == raw[column].mode().iloc[0]).mean():.0%})"
                )
                user = str(user)
        else:
            for nominal in features.NOMINAL_COLUMNS:
                if name.startswith(f"{nominal}_"):
                    column, value = nominal, name[len(nominal) + 1 :]
                    break
            user = str(profile[column])
            reference = f"{(raw[column] == value).mean():.0%} of dataset"
        records.append(
            {
                "Feature": artifacts.FEATURE_LABELS.get(column, column),
                "Your value": user,
                "Dataset": reference,
                "SHAP push": f"{record.contribution:+.4f}",
            }
        )
    return pd.DataFrame(records)


def _global_importance_chart() -> go.Figure:
    importance = artifacts.load_report_csv("shap_importance.csv").head(15)
    importance = importance.assign(
        label=[artifacts.friendly_feature_name(n) for n in importance["feature"]]
    ).iloc[::-1]
    figure = go.Figure(
        go.Bar(
            x=importance["mean_abs_shap"],
            y=importance["label"],
            orientation="h",
            marker_color=MAIN_COLOR,
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
    )
    figure.update_layout(
        title="Mean |SHAP|, top 15 (reports/shap_importance.csv)",
        xaxis_title="mean |SHAP value|",
        height=420,
        margin=dict(l=10, r=10, t=40, b=10),
        template="plotly_white",
    )
    return figure


def _calibration_panel(raw: pd.DataFrame) -> None:
    """Reliability curve of the out-of-fold scores (reports/calibration.json)."""
    curve = artifacts.load_report_json("calibration.json")
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(dash="dash", color=BENCH_COLOR),
            name="perfectly calibrated",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=curve["bin_mean_predicted"],
            y=curve["bin_fraction_positive"],
            mode="lines+markers",
            line=dict(color=MAIN_COLOR),
            name="out-of-fold",
        )
    )
    figure.update_layout(
        title=f"Reliability curve (raw OOF Brier {curve['oof_brier_raw']:.4f})",
        xaxis_title="mean predicted P(switch)",
        yaxis_title="observed positive fraction",
        height=420,
        margin=dict(l=10, r=10, t=40, b=10),
        template="plotly_white",
    )
    st.plotly_chart(figure, width="stretch")
    st.caption(
        f"Recalibration methods compared out-of-fold (CV Brier): "
        + ", ".join(
            f"{name} {brier:.4f}" for name, brier in curve["methods_cv_brier"].items()
        )
        + ". Sigmoid wins and is the selected calibration; the calculator maps "
        "raw scores through the reliability curve above."
    )


def _segment_frame(df: pd.DataFrame, column: str) -> pd.DataFrame:
    table = df.groupby(column, observed=True).agg(
        Responses=(column, "size"),
        switch_rate=(
            config.TARGET_COLUMN,
            lambda s: (s == config.POSITIVE_LABEL).mean(),
        ),
    )
    table["switch_rate"] = (table["switch_rate"] * 100).round(1)
    table = table.sort_values("switch_rate", ascending=False).reset_index()
    table = table.rename(columns={column: artifacts.FEATURE_LABELS[column]})
    return table.rename(columns={"switch_rate": "Switch share (%)"})
