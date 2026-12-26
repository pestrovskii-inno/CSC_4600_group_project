"""Projection view (architecture.md 6.1): historical weekly share plus the
8-week forecast with 80/95% bands, the M1/M2 backtest comparison, and the
reskilling what-if scenario.

Every number comes from reports/: weekly_series.csv, projection_forecast.csv,
backtest_summary.csv, projection_metrics.json, scenario.csv, metrics.json.
The what-if is recomputed live with the fitted final pipeline on the
deterministically reproduced holdout part; at the artifact's own scenario
points it reproduces reports/scenario.csv exactly.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from group_project import config, features
from group_project.dashboard import artifacts

MAIN_COLOR = "#4c78a8"
RISK_COLOR = "#e45756"
BENCH_COLOR = "#9ca3af"

METHOD_LABELS = {
    "holt_damped": "Holt damped trend (M1)",
    "sarima": "SARIMA (M2)",
    "naive": "Naive (last value, benchmark)",
    "mean_history": "Mean of history (benchmark)",
}


def render(df: pd.DataFrame) -> None:
    st.title("Projection — weekly share at risk, next 8 weeks")
    series = artifacts.load_report_csv("weekly_series.csv")
    forecast = artifacts.load_report_csv("projection_forecast.csv")
    summary = artifacts.load_report_csv("backtest_summary.csv")
    projection_metrics = artifacts.load_report_json("projection_metrics.json")

    _honest_banner(projection_metrics)

    cards = st.columns(4)
    characteristics = projection_metrics["series_characteristics"]
    cards[0].metric(
        "Chosen method",
        "Holt damped trend",
        help="Lowest RMSE of the two model methods (M1/M2) on the last-8-weeks "
        "validation window; naive is lower still, hence the banner above.",
        border=True,
    )
    cards[1].metric(
        "Forecast level (8 weeks, flat)",
        f"{forecast['point'].mean():.1%}",
        f"points {forecast['point'].min():.3f}–{forecast['point'].max():.3f}",
        delta_color="off",
        border=True,
    )
    cards[2].metric(
        "80% band",
        f"{forecast['lower_80'].min():.1%}–{forecast['upper_80'].max():.1%}",
        border=True,
    )
    cards[3].metric(
        "95% band",
        f"{forecast['lower_95'].min():.1%}–{forecast['upper_95'].max():.1%}",
        border=True,
    )

    st.plotly_chart(_forecast_chart(series, forecast), width="stretch")
    st.caption(
        f"{characteristics['n_weeks']} observed ISO weeks, mean share "
        f"{characteristics['mean_share']:.4f} ± {characteristics['share_std']:.4f}. "
        f"Spearman week-vs-share p = {characteristics['spearman_week_vs_share_p']:.3f}: "
        "no trend, no seasonality detectable in < 12 months of data — the honest "
        "projection is a stable share with uncertainty, not a trend claim. The "
        "series is noisy (~9 positives per week), so binomial wobble dominates."
    )

    st.subheader("Method comparison (rolling-origin backtest)")
    comparison = summary.assign(
        method=summary["method"].map(METHOD_LABELS)
    ).sort_values("rmse_last8")
    st.dataframe(
        comparison,
        hide_index=True,
        width="stretch",
        column_config={
            "rmse_all_origins": st.column_config.NumberColumn("RMSE all origins"),
            "rmse_last8": st.column_config.NumberColumn("RMSE last 8 weeks"),
            "mae_last8": st.column_config.NumberColumn("MAE last 8 weeks"),
            "coverage_80_last8": st.column_config.NumberColumn(
                "80% coverage", format="%.3f"
            ),
            "coverage_95_last8": st.column_config.NumberColumn(
                "95% coverage", format="%.3f"
            ),
        },
    )
    st.plotly_chart(_rmse_chart(summary), width="stretch")
    chosen = projection_metrics["chosen_method_coverage"]
    st.caption(
        f"Interval coverage of the chosen method on the last 8 weeks: "
        f"{chosen['coverage_80']:.3f} at the nominal 80% and "
        f"{chosen['coverage_95']:.3f} at the nominal 95% — the model-method "
        "intervals under-cover; the benchmark intervals are wider. "
        "beats_naive_last8 = false in reports/projection_metrics.json: no "
        "point-forecast skill claim is made."
    )

    st.subheader("What-if scenario: reskilling hours")
    _scenario_panel(df)


def _honest_banner(projection_metrics: dict) -> None:
    if projection_metrics["beats_naive_last8"]:
        return
    rmse = projection_metrics["rmse_last8"]
    st.warning(
        "**The model methods do not beat the naive benchmark.** On the last "
        f"8 weeks, naive (last value) RMSE {rmse['naive']:.4f} < mean-of-history "
        f"{rmse['mean_history']:.4f} < Holt damped {rmse['holt_damped']:.4f} < "
        f"SARIMA {rmse['sarima']:.4f}. The 8-week forecast below is therefore "
        "presented as a stable-share-plus-uncertainty summary, not as a "
        "skill claim over naive."
    )


def _forecast_chart(series: pd.DataFrame, forecast: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    figure.add_vline(
        x=forecast["week"].iloc[0], line=dict(dash="dot", color=BENCH_COLOR)
    )
    figure.add_trace(
        go.Scatter(
            x=series["week"],
            y=series["share"] * 100,
            name="Observed weekly share",
            line=dict(color=MAIN_COLOR),
            hovertemplate="%{x|%Y-%m-%d}: %{y:.1f}%<extra></extra>",
        )
    )
    for level, opacity in (("95", 0.15), ("80", 0.30)):
        figure.add_trace(
            go.Scatter(
                x=forecast["week"],
                y=forecast[f"upper_{level}"] * 100,
                mode="lines",
                line=dict(width=0),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=forecast["week"],
                y=forecast[f"lower_{level}"] * 100,
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor=f"rgba(228, 87, 86, {opacity})",
                name=f"{level}% band",
                hoverinfo="skip",
            )
        )
    figure.add_trace(
        go.Scatter(
            x=forecast["week"],
            y=forecast["point"] * 100,
            name="Forecast (Holt damped)",
            line=dict(color=RISK_COLOR, dash="dash"),
            hovertemplate="%{x|%Y-%m-%d}: %{y:.2f}%<extra></extra>",
        )
    )
    figure.update_layout(
        title="Weekly career-switch share: 44 observed weeks and the 8-week projection",
        yaxis_title="share answering Yes (%)",
        legend=dict(orientation="h", y=1.1),
        height=430,
        margin=dict(l=10, r=10, t=60, b=10),
        template="plotly_white",
    )
    return figure


def _rmse_chart(summary: pd.DataFrame) -> go.Figure:
    table = summary.sort_values("rmse_last8")
    benchmarks = {"naive", "mean_history"}
    colors = [
        BENCH_COLOR if method in benchmarks else MAIN_COLOR
        for method in table["method"]
    ]
    figure = go.Figure(
        go.Bar(
            x=[METHOD_LABELS[m] for m in table["method"]],
            y=table["rmse_last8"],
            marker_color=colors,
            text=[f"{value:.4f}" for value in table["rmse_last8"]],
            textposition="outside",
            hovertemplate="%{x}: RMSE %{y:.4f}<extra></extra>",
        )
    )
    figure.update_layout(
        title="RMSE on the last 8 validation weeks (lower is better)",
        yaxis_title="RMSE",
        height=320,
        margin=dict(l=10, r=10, t=40, b=10),
        template="plotly_white",
    )
    return figure


def _scenario_panel(df: pd.DataFrame) -> None:
    """Live what-if on the holdout population, disclosed as measured behaviour."""
    with st.expander(
        "Read this first: the scenario moves risk the “wrong” way (measured behaviour)",
        expanded=True,
    ):
        st.markdown(
            """
In this synthetic dataset the model learned a **positive** association between
reskilling hours and career-switch risk — respondents who already invest more
reskilling hours report higher anxiety and perceived threat (self-selection),
and the classifier picked that up. Adding reskilling hours therefore **raises**
the predicted share: +0.65 pp at +5 h and +0.57 pp at +10 h for the full
holdout (reports/scenario.csv; +10 h with coping switched to Active Upskilling:
+0.59 pp). This panel shows the model's actual behaviour and must not be read
as a causal effect estimate — the report discloses the same caveat.
"""
        )
    pipeline = artifacts.load_pipeline("final")
    metadata = artifacts.load_model_metadata("final")
    threshold = float(metadata["threshold"])
    holdout = artifacts.load_holdout_population()
    population = _filter_holdout(holdout, df)
    if population.empty:
        st.warning("No holdout rows match the current filters.")
        return

    controls = st.columns([1, 2])
    segment = controls[0].selectbox(
        "Segment (industry)",
        ["All industries"] + sorted(population["industry"].unique()),
    )
    extra_hours = controls[1].slider(
        "Additional reskilling hours per month",
        0.0,
        15.0,
        0.0,
        1.0,
        help="0 h = factual population. The counterfactual adds hours on top "
        "of the observed ones, mirroring reports/scenario.csv.",
    )
    active_upskilling = st.checkbox(
        "Also switch coping mechanism to “Active Upskilling”"
    )

    X = population[features.feature_columns()]
    factual_proba = pipeline.predict_proba(X)[:, 1]
    counterfactual = X.copy()
    if extra_hours > 0:
        counterfactual["reskilling_hours_per_month"] = (
            counterfactual["reskilling_hours_per_month"] + extra_hours
        )
    if active_upskilling:
        counterfactual["coping_mechanism"] = "Active Upskilling"
    scenario_proba = pipeline.predict_proba(counterfactual)[:, 1]

    segment_mask = (
        population["industry"] == segment
        if segment != "All industries"
        else pd.Series(True, index=population.index)
    ).to_numpy()
    segment_factual = float(factual_proba[segment_mask].mean())
    segment_scenario = float(scenario_proba[segment_mask].mean())
    segment_above_factual = float((factual_proba[segment_mask] >= threshold).mean())
    segment_above_scenario = float((scenario_proba[segment_mask] >= threshold).mean())

    cards = st.columns(4)
    cards[0].metric("Predicted share, factual", f"{segment_factual:.1%}", border=True)
    cards[1].metric(
        "Predicted share, scenario",
        f"{segment_scenario:.1%}",
        f"{(segment_scenario - segment_factual) * 100:+.2f} pp",
        delta_color="inverse",
        border=True,
    )
    cards[2].metric(
        "Above decision threshold",
        f"{segment_above_factual:.1%} → {segment_above_scenario:.1%}",
        help="Fraction of the population whose raw score reaches the tuned "
        "decision threshold, factual then scenario.",
        delta_color="off",
        border=True,
    )
    cards[3].metric("Population size", f"{int(segment_mask.sum()):,}", border=True)
    st.caption(
        "The delta is the model's measured behaviour under the counterfactual, "
        "not a causal effect estimate."
    )

    scenario_table = artifacts.load_report_csv("scenario.csv")
    st.markdown("**Canonical scenario artifact (reports/scenario.csv)**")
    st.dataframe(
        scenario_table,
        hide_index=True,
        width="stretch",
        column_config={
            "predicted_share": st.column_config.NumberColumn(
                "Predicted share", format="%.4f"
            ),
            "share_above_threshold": st.column_config.NumberColumn(
                "Share above threshold", format="%.4f"
            ),
            "delta_pp_vs_factual": st.column_config.NumberColumn(
                "Δ vs factual (pp)", format="%+.2f"
            ),
        },
    )
    st.plotly_chart(_scenario_delta_chart(scenario_table), width="stretch")


def _filter_holdout(holdout: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Apply the shared sidebar filters to the reproduced holdout part."""
    return holdout[holdout[config.ID_COLUMN].isin(df[config.ID_COLUMN])]


def _scenario_delta_chart(scenario_table: pd.DataFrame) -> go.Figure:
    per_industry = scenario_table[
        (scenario_table["segment"] != "all")
        & (scenario_table["scenario"] == "reskilling_plus_10h")
    ].sort_values("delta_pp_vs_factual")
    colors = [
        RISK_COLOR if value > 0 else MAIN_COLOR
        for value in per_industry["delta_pp_vs_factual"]
    ]
    figure = go.Figure(
        go.Bar(
            x=per_industry["delta_pp_vs_factual"],
            y=per_industry["segment"],
            orientation="h",
            marker_color=colors,
            text=[f"{value:+.2f}" for value in per_industry["delta_pp_vs_factual"]],
            textposition="outside",
            hovertemplate="%{y}: %{x:+.2f} pp<extra></extra>",
        )
    )
    figure.update_layout(
        title="Δ predicted switch share at +10 reskilling hours, per industry "
        "(reports/scenario.csv)",
        xaxis_title="Δ vs factual (pp)",
        height=320,
        margin=dict(l=10, r=10, t=40, b=10),
        template="plotly_white",
    )
    return figure
