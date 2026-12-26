"""Overview view (architecture.md 6.1): KPI cards, distributions, risk by
country / industry / income / AI exposure. All numbers are descriptive
statistics of the raw survey, restricted by the shared sidebar filters."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from group_project import config
from group_project.dashboard import artifacts

MAIN_COLOR = "#4c78a8"


def render(df: pd.DataFrame) -> None:
    st.title("Overview")
    quality = artifacts.load_report_json("data_quality.json")
    overall_rate = quality["positive_rate"]
    st.caption(
        "Descriptive view of the raw survey responses. The binary target is "
        f"`{config.TARGET_COLUMN}` (Yes = likely to switch careers within 2 years)."
    )
    if df.empty:
        st.warning("No responses match the current filters.")
        return

    rate = float((df[config.TARGET_COLUMN] == config.POSITIVE_LABEL).mean())
    cards = st.columns(4)
    cards[0].metric("Responses", f"{len(df):,}", border=True)
    cards[1].metric(
        "Share likely to switch",
        f"{rate:.1%}",
        delta=f"{(rate - overall_rate) * 100:+.1f} pp vs dataset",
        delta_color="inverse",
        border=True,
    )
    cards[2].metric(
        "Mean AI anxiety", f"{df['ai_anxiety_score'].mean():.1f}", border=True
    )
    segments = _top_segments(df)
    if not segments.empty:
        cards[3].metric(
            "Top-risk industry",
            segments.iloc[0]["industry"],
            f"{segments.iloc[0]['switch_rate']:.1%} (n={int(segments.iloc[0]['n'])})",
            delta_color="inverse",
            border=True,
        )

    if not segments.empty:
        st.subheader("Top risk segments (industries, at least 50 responses)")
        segment_cards = st.columns(len(segments))
        for card, (_, row) in zip(segment_cards, segments.iterrows()):
            card.metric(
                row["industry"],
                f"{row['switch_rate']:.1%}",
                f"n={int(row['n'])}",
                delta_color="off",
                border=True,
            )

    st.subheader("Switch risk across score distributions")
    columns = st.columns(3)
    for column, name in zip(columns, ("ai_anxiety_score", "burnout_score", "age")):
        column.plotly_chart(_risk_by_bins(df, name), width="stretch")

    st.subheader("Risk by category")
    grid = st.columns(2)
    for place, column in zip(
        grid + grid, ("country", "industry", "income_bracket", "ai_exposure_at_work")
    ):
        place.plotly_chart(_risk_by_category(df, column), width="stretch")

    with st.expander("Data quality (reports/data_quality.json)"):
        st.markdown(
            f"""
- {quality["n_rows"]:,} responses x {quality["n_columns"]} columns, {quality["date_min"]} to {quality["date_max"]} ({quality["n_weeks"]} ISO weeks, {quality["min_weekly_responses"]}-{quality["max_weekly_responses"]} responses per week).
- Target: {quality["target_counts"]["Yes"]:,} Yes / {quality["target_counts"]["No"]:,} No ({quality["positive_rate"]:.1%} positive).
- Missing values: {quality["n_missing_by_column"]} — the dataset README claims none; the audit found them. NaN and the literal `"None"` in `reskilling_platform` are merged into one category upstream.
- Duplicate respondent ids: {quality["n_duplicate_ids"]}; duplicate rows: {quality["n_duplicate_rows"]}.
- The data is synthetic; all findings are methodological.
"""
        )


def _top_segments(df: pd.DataFrame, min_n: int = 50) -> pd.DataFrame:
    """Industries ranked by switch rate among sufficiently sized groups."""
    table = _switch_table(df, "industry")
    return table[table["n"] >= min_n].head(3)


def _switch_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    grouped = df.groupby(column, observed=True).agg(
        n=(column, "size"),
        switch_rate=(
            config.TARGET_COLUMN,
            lambda s: (s == config.POSITIVE_LABEL).mean(),
        ),
    )
    return grouped.sort_values("switch_rate", ascending=False).reset_index()


def _risk_by_bins(df: pd.DataFrame, column: str, q: int = 6) -> go.Figure:
    """Switch rate per quantile bin of a numeric feature; n in the hover."""
    binned = pd.qcut(df[column], q=q, duplicates="drop")
    table = _switch_table(df.assign(_bin=binned), "_bin")
    labels = [f"{interval.left:g}–{interval.right:g}" for interval in table["_bin"]]
    figure = go.Figure(
        go.Bar(
            x=labels,
            y=table["switch_rate"] * 100,
            marker_color=MAIN_COLOR,
            customdata=table["n"],
            hovertemplate="%{x}: %{y:.1f}% switch share (n=%{customdata:,})<extra></extra>",
        )
    )
    figure.update_layout(
        title=artifacts.FEATURE_LABELS[column],
        yaxis_title="switch share (%)",
        xaxis_title=None,
        height=300,
        margin=dict(l=10, r=10, t=40, b=10),
        template="plotly_white",
    )
    return figure


def _risk_by_category(df: pd.DataFrame, column: str) -> go.Figure:
    """Switch rate per category, largest at the top."""
    table = _switch_table(df, column)
    figure = go.Figure(
        go.Bar(
            x=table["switch_rate"] * 100,
            y=table[column].astype(str),
            orientation="h",
            marker_color=MAIN_COLOR,
            customdata=table["n"],
            hovertemplate="%{y}: %{x:.1f}% switch share (n=%{customdata:,})<extra></extra>",
        )
    )
    figure.update_yaxes(autorange="reversed")
    figure.update_layout(
        title=artifacts.FEATURE_LABELS[column],
        xaxis_title="switch share (%)",
        height=340,
        margin=dict(l=10, r=10, t=40, b=10),
        template="plotly_white",
    )
    return figure
