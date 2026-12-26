"""Projection (architecture.md section 5): weekly aggregation, M1 Holt damped
trend / M2 SARIMA, rolling-origin backtest against naive benchmarks, 8-week
forecast with 80/95% intervals, and the reskilling what-if scenario."""

import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from group_project import config, data_loading

METHODS = ("naive", "mean_history", "holt_damped", "sarima")
SARIMAX_GRID = [
    (p, d, q)
    for p in (0, 1, 2)
    for d in (0, 1)
    for q in (0, 1, 2)
    if (p, d, q) != (0, 0, 0)
]


# --- weekly aggregation -----------------------------------------------------------


def weekly_series(df: pd.DataFrame) -> pd.DataFrame:
    """Weekly share of 'Yes' plus the two dashboard secondary series.

    All 44 ISO weeks are present in the raw data; a reindex over the full
    weekly range with interpolation keeps the function correct if future data
    has empty weeks (empty weeks keep n_responses=0).
    """
    bucketed = data_loading.weekly_bucket(df).assign(
        _is_positive=(df[config.TARGET_COLUMN] == config.POSITIVE_LABEL).astype(int)
    )
    grouped = bucketed.groupby("week")
    series = pd.DataFrame(
        {
            "n_responses": grouped.size(),
            "n_positive": grouped["_is_positive"].sum(),
            "mean_anxiety": grouped["ai_anxiety_score"].mean(),
        }
    )
    full_index = pd.date_range(
        series.index.min(), series.index.max(), freq="W-MON", name="week"
    )
    series = series.reindex(full_index)
    series["share"] = (series["n_positive"] / series["n_responses"]).interpolate(
        limit_direction="both"
    )
    series["mean_anxiety"] = series["mean_anxiety"].interpolate(limit_direction="both")
    series["n_responses"] = series["n_responses"].fillna(0).astype(int)
    return series.reset_index()


# --- forecasting methods ----------------------------------------------------------


def _gaussian_intervals(sigma: float, horizon: int, levels) -> dict:
    z = {level: norm.ppf(0.5 + level / 2) for level in levels}
    spreads = {
        level: np.array([z[level] * sigma * np.sqrt(h + 1) for h in range(horizon)])
        for level in levels
    }
    return spreads


def forecast_method(
    method: str, values: np.ndarray, horizon: int, levels=config.CONFIDENCE_LEVELS
) -> dict:
    """Fit one method on the training window and forecast `horizon` steps.

    Returns {"point": array, "intervals": {level: (lower, upper)}}. Point
    forecasts are clipped to [0, 1] because the series is a share.
    """
    if method == "naive":
        point = np.full(horizon, values[-1])
        sigma = float(np.std(np.diff(values), ddof=1)) if len(values) > 2 else 0.1
        spreads = _gaussian_intervals(sigma, horizon, levels)
        intervals = {
            level: (point - spreads[level], point + spreads[level]) for level in levels
        }
    elif method == "mean_history":
        point = np.full(horizon, float(np.mean(values)))
        sigma = float(np.std(values, ddof=1))
        spreads = _gaussian_intervals(sigma, horizon, levels)
        intervals = {
            level: (point - spreads[level], point + spreads[level]) for level in levels
        }
    elif method == "holt_damped":
        point, intervals = _holt_forecast(values, horizon, levels)
    elif method == "sarima":
        point, intervals = _sarima_forecast(values, horizon, levels)
    else:
        raise ValueError(f"Unknown method: {method}")
    return {
        "point": np.clip(point, 0.0, 1.0),
        "intervals": {
            level: (np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0))
            for level, (lo, hi) in intervals.items()
        },
    }


def _holt_forecast(values: np.ndarray, horizon: int, levels) -> tuple[np.ndarray, dict]:
    """M1: ETS with damped additive trend; model-based prediction intervals."""
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    series = pd.Series(np.asarray(values, dtype=float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ETSModel(
            series,
            error="add",
            trend="add",
            damped_trend=True,
            initialization_method="estimated",
        )
        fit = model.fit(disp=False)
        point = np.asarray(fit.forecast(horizon))
        n = len(series)
        intervals = {}
        for level in levels:
            frame = fit.get_prediction(start=n, end=n + horizon - 1).summary_frame(
                alpha=1 - level
            )
            intervals[level] = (
                frame["pi_lower"].to_numpy(),
                frame["pi_upper"].to_numpy(),
            )
    return point, intervals


def _sarima_forecast(
    values: np.ndarray, horizon: int, levels
) -> tuple[np.ndarray, dict]:
    """M2: SARIMA order chosen by AIC on the training window. No seasonal term:
    the series covers fewer than 12 months, seasonality is reported as absent."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        best_aic, best_fit = np.inf, None
        for order in SARIMAX_GRID:
            try:
                fit = SARIMAX(
                    values.astype(float),
                    order=order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit(disp=False)
            except Exception:
                continue
            if np.isfinite(fit.aic) and fit.aic < best_aic:
                best_aic, best_fit = fit.aic, fit
        if best_fit is None:
            raise RuntimeError("SARIMAX failed on every grid order")
        forecast = best_fit.get_forecast(horizon)
        point = np.asarray(forecast.predicted_mean)
        intervals = {}
        for level in levels:
            bounds = forecast.conf_int(alpha=1 - level)
            if isinstance(bounds, np.ndarray):
                intervals[level] = (bounds[:, 0], bounds[:, 1])
            else:
                intervals[level] = (
                    bounds.iloc[:, 0].to_numpy(),
                    bounds.iloc[:, 1].to_numpy(),
                )
    return point, intervals


# --- validation -------------------------------------------------------------------


def backtest(
    series: pd.DataFrame,
    horizon=config.BACKTEST_FORECAST_HORIZON,
    methods: tuple = METHODS,
) -> pd.DataFrame:
    """Rolling-origin backtest: train on weeks 1..t, forecast t+1..t+horizon, step forward.

    The origins whose forecasts reach into the last 8 weeks form the final
    validation window required by the brief; interval coverage is measured on
    the same window.
    """
    values = series["share"].to_numpy()
    n = len(values)
    records = []
    for t in range(horizon, n, horizon):
        train_values, actual = values[:t], values[t : t + horizon]
        for method in methods:
            forecast = forecast_method(method, train_values, min(horizon, n - t))
            point = forecast["point"]
            errors = actual[: len(point)] - point
            records.append(
                {
                    "method": method,
                    "origin_week": int(t),
                    "forecast_weeks": f"{t + 1}-{t + len(point)}",
                    "is_last8": t + len(point) > n - config.BACKTEST_LAST_WEEKS,
                    "abs_error": float(np.mean(np.abs(errors))),
                    "squared_error": float(np.mean(errors**2)),
                    **_coverage(actual[: len(point)], forecast["intervals"]),
                }
            )
    return pd.DataFrame(records)


def _coverage(actual: np.ndarray, intervals: dict) -> dict:
    return {
        f"coverage_{int(level * 100)}": float(
            np.mean((actual >= lower) & (actual <= upper))
        )
        for level, (lower, upper) in intervals.items()
    }


def backtest_summary(backtest_df: pd.DataFrame) -> pd.DataFrame:
    """MAE/RMSE per method over the full rolling origin and the last-8-weeks window."""
    rows = []
    for method, group in backtest_df.groupby("method"):
        last8 = group[group["is_last8"]]
        rows.append(
            {
                "method": method,
                "rmse_all_origins": round(
                    float(np.sqrt(group["squared_error"].mean())), 4
                ),
                "rmse_last8": round(float(np.sqrt(last8["squared_error"].mean())), 4),
                "mae_last8": round(float(last8["abs_error"].mean()), 4),
                "coverage_80_last8": round(float(last8["coverage_80"].mean()), 4),
                "coverage_95_last8": round(float(last8["coverage_95"].mean()), 4),
            }
        )
    return pd.DataFrame(rows)


# --- CLI entry points --------------------------------------------------------------


def make_projection() -> dict:
    """Backtest all methods, select the final one, produce the 8-week forecast and artifacts."""
    df = data_loading.load_raw()
    series = weekly_series(df)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    series.to_csv(config.REPORTS_DIR / "weekly_series.csv", index=False)

    backtest_df = backtest(series)
    backtest_df.to_csv(config.REPORTS_DIR / "backtest.csv", index=False)
    summary = backtest_summary(backtest_df)
    summary.to_csv(config.REPORTS_DIR / "backtest_summary.csv", index=False)

    naive_rmse = float(summary.loc[summary["method"] == "naive", "rmse_last8"].iloc[0])
    models = summary[summary["method"].isin(("holt_damped", "sarima"))]
    chosen = models.sort_values("rmse_last8").iloc[0]
    beats_naive = bool(chosen["rmse_last8"] < naive_rmse)

    values = series["share"].to_numpy()
    forecast = forecast_method(str(chosen["method"]), values, config.FORECAST_HORIZON)
    future_weeks = pd.date_range(
        series["week"].iloc[-1] + pd.Timedelta(weeks=1),
        periods=config.FORECAST_HORIZON,
        freq="W-MON",
    )
    forecast_frame = pd.DataFrame(
        {"week": future_weeks, "point": np.round(forecast["point"], 4)}
    )
    for level, (lower, upper) in forecast["intervals"].items():
        forecast_frame[f"lower_{int(level * 100)}"] = np.round(lower, 4)
        forecast_frame[f"upper_{int(level * 100)}"] = np.round(upper, 4)
    forecast_frame.to_csv(config.REPORTS_DIR / "projection_forecast.csv", index=False)

    method_points = {
        method: forecast_method(method, values, config.FORECAST_HORIZON)["point"]
        for method in ("holt_damped", "sarima")
    }

    payload = {
        "chosen_method": str(chosen["method"]),
        "beats_naive_last8": beats_naive,
        "rmse_last8": {
            row["method"]: row["rmse_last8"] for _, row in summary.iterrows()
        },
        "chosen_method_coverage": {
            "coverage_80": float(chosen["coverage_80_last8"]),
            "coverage_95": float(chosen["coverage_95_last8"]),
        },
        "series_characteristics": {
            "n_weeks": int(len(series)),
            "mean_share": round(float(series["share"].mean()), 4),
            "share_std": round(float(series["share"].std()), 4),
            "spearman_week_vs_share_p": round(
                float(
                    spearmanr(
                        series["week"].map(pd.Timestamp.toordinal), series["share"]
                    ).pvalue
                ),
                4,
            ),
        },
    }
    data_loading.write_json(config.REPORTS_DIR / "projection_metrics.json", payload)
    _plot_projection(series, forecast_frame, method_points, summary)
    return payload


def _plot_projection(series, forecast_frame, method_points, summary) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 8), height_ratios=[2, 1])
    ax.plot(
        series["week"], series["share"], color="#4c78a8", label="observed weekly share"
    )
    ax.plot(
        forecast_frame["week"],
        forecast_frame["point"],
        color="#e45756",
        label="forecast (chosen method)",
    )
    ax.fill_between(
        forecast_frame["week"],
        forecast_frame["lower_95"],
        forecast_frame["upper_95"],
        color="#e45756",
        alpha=0.15,
        label="95% interval",
    )
    ax.fill_between(
        forecast_frame["week"],
        forecast_frame["lower_80"],
        forecast_frame["upper_80"],
        color="#e45756",
        alpha=0.3,
        label="80% interval",
    )
    for method, points in method_points.items():
        ax.plot(
            forecast_frame["week"],
            points,
            linestyle=":",
            linewidth=1,
            label=f"{method} point forecast",
        )
    ax.axhline(series["share"].mean(), color="grey", linewidth=0.8, linestyle="--")
    ax.set_ylabel("weekly share answering Yes")
    ax.set_title("Weekly career-switch risk share: history and 8-week projection")
    ax.legend(fontsize=8, loc="upper left", ncols=2)

    ax2.bar(summary["method"], summary["rmse_last8"], color="#4c78a8", alpha=0.8)
    ax2.set_ylabel("RMSE, last 8 weeks")
    ax2.set_title("Rolling-origin backtest error (lower is better)")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "projection.png", dpi=150)
    plt.close(fig)


# --- what-if scenario (architecture.md 5.4) ----------------------------------------


def run_scenario() -> pd.DataFrame:
    """Counterfactual reskilling scenarios scored with the final classifier.

    The scenario asks 'what if the company invests X more reskilling hours per
    month in this population', not 'what if the reported value had been
    different', so the counterfactual adds hours on top of the observed ones.
    """
    pipeline = _load_final_pipeline()
    metadata = _read_json(config.MODELS_DIR / "final_metadata.json")
    X_test, _ = data_loading.load_prepared("test")
    threshold = float(metadata["threshold"])

    scenarios = {
        "factual": X_test,
        "reskilling_plus_5h": _with_reskilling(X_test, 5.0),
        "reskilling_plus_10h": _with_reskilling(X_test, 10.0),
        "reskilling_plus_10h_and_active_upskilling": _with_reskilling(
            _with_coping(X_test, "Active Upskilling"), 10.0
        ),
    }
    factual_proba = pipeline.predict_proba(X_test)[:, 1]
    factual_share = float(factual_proba.mean())

    records = [
        _scenario_record(
            "all", "factual", X_test, factual_proba, factual_share, threshold
        )
    ]
    for name, population in scenarios.items():
        if name == "factual":
            continue
        records.append(
            _scenario_record(
                "all",
                name,
                population,
                pipeline.predict_proba(population)[:, 1],
                factual_share,
                threshold,
            )
        )

    # Per-industry breakdown for the strongest intervention.
    mask_industries = X_test["industry"].value_counts().head(5).index
    segment = scenarios["reskilling_plus_10h"]
    segment_proba = pipeline.predict_proba(segment)[:, 1]
    for industry in mask_industries:
        mask = (X_test["industry"] == industry).to_numpy()
        records.append(
            _scenario_record(
                industry,
                "reskilling_plus_10h",
                segment[mask],
                segment_proba[mask],
                float(factual_proba[mask].mean()),
                threshold,
            )
        )
    table = pd.DataFrame(records)
    table.to_csv(config.REPORTS_DIR / "scenario.csv", index=False)
    return table


def _scenario_record(
    segment, scenario, population, proba, factual_share, threshold
) -> dict:
    return {
        "segment": segment,
        "scenario": scenario,
        "n": int(len(population)),
        "predicted_share": round(float(np.mean(proba)), 4),
        "share_above_threshold": round(float((proba >= threshold).mean()), 4),
        "delta_pp_vs_factual": round(float((np.mean(proba) - factual_share) * 100), 2),
    }


def _load_final_pipeline():
    import joblib

    return joblib.load(config.MODELS_DIR / "final_pipeline.joblib")


def _read_json(path) -> dict:
    return json.loads(path.read_text())


def _with_reskilling(X: pd.DataFrame, extra_hours: float) -> pd.DataFrame:
    counterfactual = X.copy()
    counterfactual["reskilling_hours_per_month"] = (
        counterfactual["reskilling_hours_per_month"] + extra_hours
    )
    return counterfactual


def _with_coping(X: pd.DataFrame, value: str) -> pd.DataFrame:
    counterfactual = X.copy()
    counterfactual["coping_mechanism"] = value
    return counterfactual
