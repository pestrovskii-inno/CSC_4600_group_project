"""Streamlit dashboard entry (architecture.md section 6).

Run with `uv run group-project dashboard` or
`uv run streamlit run src/group_project/dashboard/app.py`.
Reads models/ and reports/ artifacts only; the raw CSV supplies the
descriptive views. No training at runtime.
"""

import pandas as pd
import streamlit as st

from group_project import features
from group_project.dashboard import artifacts
from group_project.dashboard.views import overview, prediction, projection

FILTER_COLUMNS = ("country", "industry", "income_bracket", "ai_exposure_at_work")

VIEWS = ("Overview", "Prediction", "Projection")


def main() -> None:
    st.set_page_config(
        page_title="Career-switch risk dashboard",
        page_icon="bar_chart",
        layout="wide",
    )
    raw = artifacts.load_raw_data()
    st.sidebar.title("Career-switch risk")
    view = st.sidebar.radio("View", VIEWS)
    st.sidebar.divider()
    selected = _sidebar_filters(raw)
    df = _apply_filters(raw, selected)
    st.sidebar.caption(f"{len(df):,} of {len(raw):,} responses shown")
    {"Overview": overview, "Prediction": prediction, "Projection": projection}[
        view
    ].render(df)
    _footer()


def _sidebar_filters(raw: pd.DataFrame) -> dict:
    """Multi-select filters shared by all views (architecture.md 6.1)."""
    with st.sidebar:
        st.subheader("Filters")
        selected = {}
        for column in FILTER_COLUMNS:
            options = features.ORDINAL_CATEGORY_ORDER.get(
                column, sorted(raw[column].dropna().unique())
            )
            selected[column] = st.multiselect(
                artifacts.FEATURE_LABELS[column], options, default=[]
            )
        return selected


def _apply_filters(raw: pd.DataFrame, selected: dict) -> pd.DataFrame:
    mask = pd.Series(True, index=raw.index)
    for column, values in selected.items():
        if values:
            mask &= raw[column].isin(values)
    return raw.loc[mask]


def _footer() -> None:
    st.divider()
    st.caption(
        "Synthetic survey data (Kaggle: AI Job Anxiety & Career Adaptation), "
        "4,000 respondents; conclusions are methodological, not real-world "
        "findings. The dashboard reads fitted artifacts from models/ and "
        "reports/ only — nothing is trained at runtime."
    )


main()
