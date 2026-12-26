"""CLI: subcommands prepare | train | experiments | project | dashboard."""

import argparse

from group_project import config, data_loading


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="group-project", description="CSC4600 mini project pipeline (Group 4)"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser(
        "prepare", help="validate raw data, stratified 80/20 split, data-quality report"
    )
    subparsers.add_parser(
        "train", help="CV model zoo, threshold tuning, baseline artifact"
    )
    subparsers.add_parser(
        "experiments",
        help="E0-E13 improvement path, final model, explanations, holdout eval",
    )
    subparsers.add_parser(
        "project", help="weekly series, backtest, 8-week forecast, what-if scenario"
    )
    subparsers.add_parser(
        "dashboard",
        help="launch the Streamlit dashboard on the fitted artifacts (headless)",
    )
    args = parser.parse_args(argv)
    {
        "prepare": _prepare,
        "train": _train,
        "experiments": _experiments,
        "project": _project,
        "dashboard": _dashboard,
    }[args.command]()


def _prepare() -> None:
    df = data_loading.load_raw()
    quality = data_loading.data_quality_report(df)
    config.DATA_PREPARED.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df = data_loading.split_train_test(df)
    train_df.to_parquet(config.DATA_PREPARED / "train.parquet", index=False)
    test_df.to_parquet(config.DATA_PREPARED / "test.parquet", index=False)
    data_loading.write_json(config.REPORTS_DIR / "data_quality.json", quality)
    print(
        f"prepared: {quality['n_rows']} rows x {quality['n_columns']} columns, "
        f"positive rate {quality['positive_rate']:.3f}, "
        f"train {len(train_df)} / test {len(test_df)}"
    )


def _train() -> None:
    import pandas as pd

    from group_project import features, models, preprocessing, train

    X, y_str = data_loading.load_prepared("train")
    y = features.binarize_target(y_str)
    folds = train.make_folds()
    records = {}
    for name, estimator in models.model_zoo().items():
        pipeline = preprocessing.build_pipeline(estimator)
        metrics = train.cross_validate_pipeline(pipeline, X, y, folds)
        records[name] = metrics
        print(
            f"train: {name} PR-AUC {metrics['cv_pr_auc_mean']:.4f} +/- {metrics['cv_pr_auc_std']:.4f}"
        )
    best_name = max(records, key=lambda name: records[name]["cv_pr_auc_mean"])
    summary = pd.DataFrame(
        [
            {"model": name, **{k: round(v, 4) for k, v in metrics.items()}}
            for name, metrics in records.items()
        ]
    ).sort_values("cv_pr_auc_mean", ascending=False)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(config.REPORTS_DIR / "cv_summary.csv", index=False)

    best_pipeline = preprocessing.build_pipeline(models.model_zoo()[best_name])
    oof = train.oof_probabilities(best_pipeline, X, y, folds)
    threshold = train.tune_threshold(y, oof)
    calibration = train.compare_calibrators(y, oof, folds)
    fitted = train.refit_pipeline(best_pipeline, X, y)

    import joblib

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted, config.MODELS_DIR / "baseline_pipeline.joblib")
    data_loading.write_json(
        config.MODELS_DIR / "baseline_metadata.json",
        {
            "model": best_name,
            "cv": {k: round(v, 4) for k, v in records[best_name].items()},
            "threshold": round(threshold, 4),
            "calibration_method": calibration["best"],
            "calibration_cv_brier": {
                method: round(values["cv_brier"], 6)
                for method, values in calibration["methods"].items()
            },
        },
    )
    print(f"train: baseline artifact saved ({best_name}, threshold {threshold:.4f})")


def _experiments() -> None:
    from group_project import experiments

    result = experiments.run_all()
    final = result["final"]
    print(f"experiments: {len(result['log'])} runs logged, winner {result['winner']}")
    print(
        "experiments: holdout PR-AUC "
        f"{final['holdout']['pr_auc']:.4f}, F1@threshold {final['holdout']['f1_at_threshold']:.4f}"
    )


def _project() -> None:
    from group_project import projection

    payload = projection.make_projection()
    print(
        f"project: method {payload['chosen_method']}, beats naive: {payload['beats_naive_last8']}"
    )
    print(f"project: RMSE last 8 weeks {payload['rmse_last8']}")
    scenario = projection.run_scenario()
    print(f"project: {len(scenario)} scenario rows written to reports/scenario.csv")


def _dashboard() -> None:
    import sys
    from pathlib import Path

    from streamlit.web import cli as streamlit_cli

    app_path = Path(__file__).resolve().parent / "dashboard" / "app.py"
    sys.argv = ["streamlit", "run", str(app_path), "--server.headless", "true"]
    streamlit_cli.main()
