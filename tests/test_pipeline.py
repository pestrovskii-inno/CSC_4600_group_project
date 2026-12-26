"""End-to-end smoke test on a small sample (architecture.md section 8) plus
backtest/aggregation checks with a synthetic weekly series."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold, train_test_split

from group_project import (
    cli,
    config,
    data_loading,
    features,
    models,
    preprocessing,
    projection,
    train,
)

SAMPLE_ROWS = 200
SMOKE_FOLDS = 3


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    raw = data_loading.load_raw()
    kept, _ = train_test_split(
        raw,
        train_size=SAMPLE_ROWS,
        random_state=config.SEED,
        stratify=raw[config.TARGET_COLUMN],
    )
    return kept.reset_index(drop=True)


def test_end_to_end_smoke(sample):
    """Sample -> split -> CV metrics -> OOF threshold -> refit -> holdout score."""
    train_df, test_df = train_test_split(
        sample,
        test_size=0.25,
        random_state=config.SEED,
        stratify=sample[config.TARGET_COLUMN],
    )
    X_train = train_df[features.feature_columns()]
    y_train = features.binarize_target(train_df[config.TARGET_COLUMN])
    X_test = test_df[features.feature_columns()]
    y_test = features.binarize_target(test_df[config.TARGET_COLUMN])

    folds = StratifiedKFold(
        n_splits=SMOKE_FOLDS, shuffle=True, random_state=config.SEED
    )
    pipeline = preprocessing.build_pipeline(models.model_zoo()["logistic_regression"])

    metrics = train.cross_validate_pipeline(pipeline, X_train, y_train, folds)
    assert 0.0 <= metrics["cv_pr_auc_mean"] <= 1.0
    assert metrics["train_time_s"] > 0

    oof = train.oof_probabilities(pipeline, X_train, y_train, folds)
    assert oof.shape == (len(y_train),)
    assert (oof >= 0).all() and (oof <= 1).all()

    threshold = train.tune_threshold(y_train, oof)
    assert 0.0 < threshold < 1.0

    fitted = train.refit_pipeline(pipeline, X_train, y_train)
    proba = fitted.predict_proba(X_test)[:, 1]
    assert proba.shape == (len(y_test),)
    f1 = train.f1_at_threshold(y_test, proba, threshold)
    assert 0.0 <= f1 <= 1.0


def test_cli_prepare_writes_artifacts(sample, tmp_path, monkeypatch):
    """CLI prepare: split parquet files and the data-quality report on a
    patched output directory (uses the full raw file for the 4000-row check)."""
    prepared = tmp_path / "prepared"
    reports = tmp_path / "reports"
    monkeypatch.setattr(config, "DATA_PREPARED", prepared)
    monkeypatch.setattr(config, "REPORTS_DIR", reports)

    cli.main(["prepare"])

    assert (prepared / "train.parquet").exists()
    assert (prepared / "test.parquet").exists()
    quality = json.loads((reports / "data_quality.json").read_text())
    assert quality["n_rows"] == 4000
    assert quality["n_weeks"] == 44
    assert quality["target_counts"] == {"No": 3599, "Yes": 401}


def test_weekly_series_aggregation(sample):
    """Weekly buckets cover the sampled weeks with consistent counts."""
    series = projection.weekly_series(sample)
    assert {"week", "n_responses", "n_positive", "share", "mean_anxiety"} <= set(
        series.columns
    )
    assert series["n_responses"].sum() == len(sample)
    assert series["n_positive"].sum() == int(
        (sample[config.TARGET_COLUMN] == config.POSITIVE_LABEL).sum()
    )
    assert series["share"].between(0, 1).all()
    assert series["week"].is_monotonic_increasing


def test_benchmark_forecasts_and_intervals():
    """naive and mean_history produce horizon-length forecasts with intervals
    inside the unit interval (the series is a share)."""
    values = np.linspace(0.08, 0.12, 20)
    for method in ("naive", "mean_history"):
        result = projection.forecast_method(method, values, horizon=4)
        point = result["point"]
        assert point.shape == (4,)
        assert (point >= 0).all() and (point <= 1).all()
        for level in config.CONFIDENCE_LEVELS:
            lower, upper = result["intervals"][level]
            assert (lower <= upper).all()
            assert (lower >= 0).all() and (upper <= 1).all()


def test_backtest_summarizes_benchmarks_on_synthetic_series():
    """Rolling-origin backtest flags the origins that cover the last 8 weeks."""
    rng = np.random.default_rng(config.SEED)
    weeks = pd.date_range("2026-01-05", periods=24, freq="W-MON", name="week")
    share = np.clip(0.10 + rng.normal(0, 0.02, 24), 0, 1)
    series = pd.DataFrame(
        {
            "week": weeks,
            "n_responses": 90,
            "n_positive": 9,
            "share": share,
            "mean_anxiety": 50.0,
        }
    )
    backtest = projection.backtest(series, methods=("naive", "mean_history"))
    assert set(backtest["method"]) == {"naive", "mean_history"}
    summary = projection.backtest_summary(backtest)
    assert len(summary) == 2
    assert (summary["rmse_last8"] >= 0).all()
    assert backtest["is_last8"].any()
    # Only origins forecasting weeks 17-24 count towards the last-8-weeks window.
    assert set(backtest.loc[backtest["is_last8"], "origin_week"]) == {16, 20}


def test_backtest_with_holt_damped_on_synthetic_series():
    """Full backtest including M1: every origin produces errors and coverage,
    and the summary covers all benchmark rows."""
    rng = np.random.default_rng(config.SEED)
    weeks = pd.date_range("2026-01-05", periods=20, freq="W-MON", name="week")
    share = np.clip(0.10 + rng.normal(0, 0.02, 20), 0, 1)
    series = pd.DataFrame(
        {
            "week": weeks,
            "n_responses": 90,
            "n_positive": 9,
            "share": share,
            "mean_anxiety": 50.0,
        }
    )
    backtest = projection.backtest(series, methods=("naive", "holt_damped"))
    assert set(backtest["method"]) == {"naive", "holt_damped"}
    assert backtest[backtest["method"] == "holt_damped"]["abs_error"].notna().all()
    summary = projection.backtest_summary(backtest)
    assert set(summary["method"]) == {"naive", "holt_damped"}
    assert summary["rmse_last8"].notna().all()


def test_sarima_forecast_intervals():
    """M2 produces a horizon-length point forecast with ordered intervals."""
    rng = np.random.default_rng(config.SEED)
    values = np.clip(0.10 + rng.normal(0, 0.02, 44), 0, 1)
    result = projection.forecast_method("sarima", values, horizon=6)
    assert result["point"].shape == (6,)
    assert (result["point"] >= 0).all() and (result["point"] <= 1).all()
    lower, upper = result["intervals"][0.8]
    assert lower.shape == (6,) and (lower <= upper).all()


def test_scenario_counterfactual_raises_reskilling_hours(sample):
    """The what-if scenario adds hours on top of observed values, never replaces."""
    counterfactual = projection._with_reskilling(
        sample[features.feature_columns()], 5.0
    )
    original = sample[features.feature_columns()]
    assert np.allclose(
        counterfactual["reskilling_hours_per_month"],
        original["reskilling_hours_per_month"] + 5.0,
    )
