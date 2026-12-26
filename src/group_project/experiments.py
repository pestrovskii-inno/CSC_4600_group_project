"""Chapter 7 improvement experiments (architecture.md 4.3).

Every experiment uses the same StratifiedKFold object and the same primary
metric (average precision). One row per change in reports/experiment_log.csv;
kept = the change improves the running best. The final winner is refitted on
the full train part, and the holdout test set is touched exactly once here.
"""

import time
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from group_project import (
    config,
    data_loading,
    explain,
    features,
    models,
    preprocessing,
    train,
)

ZOO_EXPERIMENTS = [
    ("E0", "dummy_majority"),
    ("E1", "logistic_regression"),
    ("E2", "decision_tree"),
    ("E3", "random_forest"),
    ("E4", "xgboost"),
]

RF_SEARCH_SPACE = {
    "max_depth": [5, 8, 12, 16, None],
    "min_samples_leaf": [1, 2, 5, 10],
    "max_features": ["sqrt", 0.3, 0.5],
}
XGB_SEARCH_SPACE = {
    "max_depth": [3, 4, 5, 6, 8],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "min_child_weight": [1, 2, 5, 10],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.5, 0.7, 1.0],
    "reg_lambda": [0.1, 1.0, 10.0],
}
MI_K_VALUES = (10, 20, 40, 70)
OPTUNA_TRIALS = 40
OPTUNA_TIMEOUT_S = 600
SEARCH_ITER = 15


def run_all() -> dict:
    """Run E0-E13, write the log and improvement path, fit and save the final model."""
    X, y_str = data_loading.load_prepared("train")
    y = features.binarize_target(y_str)
    folds = train.make_folds()
    rows = []
    candidates = {}

    # E0-E4: floor baseline and the technique families.
    running_best = -np.inf
    for exp_id, name in ZOO_EXPERIMENTS:
        pipeline = preprocessing.build_pipeline(models.model_zoo()[name])
        metrics = train.cross_validate_pipeline(pipeline, X, y, folds)
        kept = metrics["cv_pr_auc_mean"] > running_best
        running_best = max(running_best, metrics["cv_pr_auc_mean"])
        _log_row(rows, exp_id, f"{name} (zoo)", metrics, kept, "")
        candidates[name] = (pipeline, metrics, False)

    # E5: random hyperparameter search on the two ensemble models.
    for base_name, builder, space in [
        ("random_forest", models.tuned_random_forest, RF_SEARCH_SPACE),
        ("xgboost", models.tuned_xgboost, XGB_SEARCH_SPACE),
    ]:
        best_params, search_score = _randomized_search(builder, space, X, y, folds)
        pipeline = preprocessing.build_pipeline(builder(best_params))
        metrics = train.cross_validate_pipeline(pipeline, X, y, folds)
        kept = metrics["cv_pr_auc_mean"] > running_best
        running_best = max(running_best, metrics["cv_pr_auc_mean"])
        _log_row(
            rows,
            "E5",
            f"RandomizedSearchCV tuned {base_name}",
            metrics,
            kept,
            f"params={_fmt_params(best_params)}; search best={search_score:.4f}",
        )
        candidates[f"{base_name}_tuned"] = (pipeline, metrics, False)

    # E6: Optuna (TPE) tuning of the primary booster; the note records which
    # booster configuration led CV before this step.
    leading_booster = _best_booster_name(candidates)
    best_params = _optuna_tune(X, y, folds)
    pipeline = preprocessing.build_pipeline(models.tuned_xgboost(best_params))
    metrics = train.cross_validate_pipeline(pipeline, X, y, folds)
    kept = metrics["cv_pr_auc_mean"] > running_best
    running_best = max(running_best, metrics["cv_pr_auc_mean"])
    _log_row(
        rows,
        "E6",
        f"Optuna TPE tuned xgboost ({leading_booster} led CV before tuning)",
        metrics,
        kept,
        f"params={_fmt_params(best_params)}",
    )
    candidates["xgboost_optuna"] = (pipeline, metrics, False)

    # E7: mutual-information top-k filter on the best model so far.
    winner_name = _winner_name(candidates)
    winner_pipeline = candidates[winner_name][0]
    _mi_sweep(winner_pipeline, X, y, folds, running_best, rows, candidates)

    # E10: proxy-audit ablation on the current best configuration.
    winner_name = _winner_name(candidates)
    pipeline, metrics, _ = candidates[winner_name]
    metrics_reduced = train.cross_validate_pipeline(
        _without_proxies(pipeline, X), X, y, folds
    )
    delta = metrics_reduced["cv_pr_auc_mean"] - metrics["cv_pr_auc_mean"]
    _log_row(
        rows,
        "E10",
        f"drop proxy columns {list(features.PROXY_COLUMNS)} from {winner_name}",
        metrics_reduced,
        False,
        f"delta PR-AUC vs full features: {delta:+.4f} (features kept, audit only)",
    )

    # E13: efficiency table for the top-3 candidates.
    _timing_table(candidates, X, y)

    # Improvement path artifact and final selection.
    log = pd.DataFrame(rows, columns=config.EXPERIMENT_LOG_COLUMNS)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    log.to_csv(config.REPORTS_DIR / "experiment_log.csv", index=False)
    _plot_improvement_path(log)

    winner_name = _winner_name(candidates)
    winner_pipeline, winner_metrics, exclude_proxies = candidates[winner_name]
    final = _finalize(
        winner_name, winner_pipeline, winner_metrics, exclude_proxies, X, y, folds
    )
    return {"log": log, "final": final, "winner": winner_name}


def _log_row(rows: list, exp_id, change, metrics, kept, notes) -> None:
    """Append one experiment-log row in the reports/experiment_log.csv schema."""
    rows.append(
        {
            "exp_id": exp_id,
            "change": change,
            "cv_pr_auc_mean": round(metrics["cv_pr_auc_mean"], 4),
            "cv_pr_auc_std": round(metrics["cv_pr_auc_std"], 4),
            "cv_f1": round(metrics["cv_f1"], 4),
            "train_time_s": round(metrics["train_time_s"], 2),
            "kept": bool(kept),
            "notes": notes,
        }
    )


def _without_proxies(pipeline: Pipeline, X) -> Pipeline:
    """Same pipeline structure as the winner, with the proxy columns removed.

    A feature-selection step keeps its score function but its k is clamped to
    the reduced preprocessor width, so the ablation stays runnable when the
    winner used SelectKBest.
    """
    probe = preprocessing.build_preprocessor(exclude_proxies=True).fit(X)
    width = int(len(probe.get_feature_names_out()))
    steps = []
    for name, step in pipeline.steps:
        if name == "preprocessor":
            steps.append((name, preprocessing.build_preprocessor(exclude_proxies=True)))
        elif name == "select":
            steps.append(
                (name, SelectKBest(step.score_func, k=min(int(step.k), width)))
            )
        else:
            steps.append((name, clone(step)))
    return Pipeline(steps)


def _randomized_search(builder, space, X, y, folds):
    """Random search over model hyperparameters, always inside the full pipeline."""
    search = RandomizedSearchCV(
        estimator=preprocessing.build_pipeline(builder({})),
        param_distributions={
            f"model__{name}": values for name, values in space.items()
        },
        n_iter=SEARCH_ITER,
        scoring="average_precision",
        cv=folds,
        random_state=config.SEED,
        n_jobs=1,
    )
    search.fit(X, y)
    best = {
        name.removeprefix("model__"): value
        for name, value in search.best_params_.items()
    }
    return best, float(search.best_score_)


def _best_booster_name(candidates: dict) -> str:
    boosters = [
        n
        for n in ("xgboost", "xgboost_tuned", "hist_gradient_boosting")
        if n in candidates
    ]
    return max(boosters, key=lambda n: candidates[n][1]["cv_pr_auc_mean"])


def _optuna_tune(X, y, folds) -> dict:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=config.SEED)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 10.0, log=True),
        }
        pipeline = preprocessing.build_pipeline(models.tuned_xgboost(params))
        return train.cross_validate_pipeline(pipeline, X, y, folds)["cv_pr_auc_mean"]

    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=OPTUNA_TRIALS, timeout=OPTUNA_TIMEOUT_S)
    return study.best_params


def _mi_sweep(base_pipeline, X, y, folds, running_best, rows, candidates) -> None:
    """E7: top-k mutual-information filter wrapped inside the pipeline."""
    model = base_pipeline.named_steps["model"]
    # k candidates are clamped to the transformed width so the sweep cannot
    # request more features than the preprocessor emits on any fold.
    width = _transformed_width(preprocessing.build_preprocessor(), X)
    best_k, best_entry, best_row_index = None, None, None
    for k in [k for k in MI_K_VALUES if k <= width]:
        pipeline = Pipeline(
            [
                ("preprocessor", preprocessing.build_preprocessor()),
                ("select", SelectKBest(mutual_info_classif, k=k)),
                ("model", clone(model)),
            ]
        )
        metrics = train.cross_validate_pipeline(pipeline, X, y, folds)
        kept = metrics["cv_pr_auc_mean"] > running_best
        running_best = max(running_best, metrics["cv_pr_auc_mean"])
        _log_row(
            rows,
            "E7",
            f"mutual-information top-{k} filter + {type(model).__name__}",
            metrics,
            kept,
            "",
        )
        if (
            best_entry is None
            or metrics["cv_pr_auc_mean"] > best_entry[1]["cv_pr_auc_mean"]
        ):
            best_k, best_entry, best_row_index = (
                k,
                (pipeline, metrics, False),
                len(rows) - 1,
            )
    if best_entry is not None:
        best_model = type(model).__name__
        candidates[f"mi_top{best_k}_{best_model}"] = best_entry
        rows[best_row_index]["notes"] = f"best k={best_k}"


def _transformed_width(preprocessor, X) -> int:
    """Number of output columns the preprocessor emits (features only, no target)."""
    fitted = preprocessor.fit(X)
    return int(len(fitted.get_feature_names_out()))


def _timing_table(candidates: dict, X, y) -> None:
    """E13: training time, model size and prediction latency for the top-3 candidates."""
    top = sorted(
        candidates.items(), key=lambda kv: kv[1][1]["cv_pr_auc_mean"], reverse=True
    )[:3]
    records = []
    sample = X.iloc[:1000]
    for name, (pipeline, metrics, _) in top:
        fitted = clone(pipeline)
        start = time.perf_counter()
        fitted.fit(X, y)
        fit_s = time.perf_counter() - start
        path = Path(config.REPORTS_DIR / f".timing_{name}.joblib")
        joblib.dump(fitted, path)
        size_mb = path.stat().st_size / 1e6
        path.unlink()
        start = time.perf_counter()
        fitted.predict_proba(sample)
        latency_ms = (time.perf_counter() - start) * 1000 / len(sample)
        records.append(
            {
                "model": name,
                "cv_pr_auc_mean": round(metrics["cv_pr_auc_mean"], 4),
                "train_time_s": round(fit_s, 2),
                "model_size_mb": round(size_mb, 3),
                "predict_latency_ms_per_record": round(latency_ms, 4),
            }
        )
    pd.DataFrame(records).to_csv(config.REPORTS_DIR / "timing.csv", index=False)


def _plot_improvement_path(log: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(log))
    ax.bar(
        x,
        log["cv_pr_auc_mean"],
        yerr=log["cv_pr_auc_std"],
        color="#4c78a8",
        alpha=0.7,
        capsize=3,
    )
    ax.plot(
        x,
        log["cv_pr_auc_mean"].cummax(),
        color="#e45756",
        marker="o",
        label="running best",
    )
    ax.axhline(0.100, color="grey", linestyle="--", linewidth=0.8)
    ax.text(len(log) - 0.5, 0.102, "dummy 0.100", fontsize=8, color="grey", ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels(
        log["exp_id"] + "\n" + log["change"].str.slice(0, 30), fontsize=7
    )
    ax.set_ylabel("CV PR-AUC (5-fold)")
    ax.set_title("Improvement path: one change at a time, same folds")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "improvement_path.png", dpi=150)
    plt.close(fig)


def _winner_name(candidates: dict) -> str:
    return max(
        candidates,
        key=lambda name: (
            candidates[name][1]["cv_pr_auc_mean"],
            -candidates[name][1]["cv_pr_auc_std"],
        ),
    )


def _fmt_params(params: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in sorted(params.items()))


def _finalize(
    winner_name, winner_pipeline, winner_metrics, exclude_proxies, X, y, folds
) -> dict:
    """Refit the winner, tune threshold + calibration on OOF, explain, touch the test set once."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    fitted = train.refit_pipeline(winner_pipeline, X, y)
    joblib.dump(fitted, config.MODELS_DIR / "final_pipeline.joblib")

    oof = train.oof_probabilities(winner_pipeline, X, y, folds)
    threshold = train.tune_threshold(y, oof)
    calibration = train.compare_calibrators(y, oof, folds)
    calibration_method = calibration["best"]
    calibration_summary = {
        "method": calibration_method,
        "cv_brier": calibration["methods"][calibration_method]["cv_brier"],
        "methods_cv_brier": {
            m: v["cv_brier"] for m, v in calibration["methods"].items()
        },
    }

    model_name = f"{winner_name} [{type(fitted.named_steps['model']).__name__}]"
    shap_status = explain.shap_summary(fitted, X)
    metadata = {
        "model": model_name,
        "pipeline_exclude_proxies": exclude_proxies,
        "cv": winner_metrics,
        "threshold": threshold,
        "calibration": calibration_summary,
        "shap": shap_status,
    }
    data_loading.write_json(config.MODELS_DIR / "final_metadata.json", metadata)

    # Explanation artifacts for the final model (train part, OOF probabilities).
    explain.permutation_importance_table(fitted, X, y)
    explain.fairness_slices(fitted, X, y, oof, threshold)
    explain.calibration_artifacts(y, oof, calibration_summary)

    # The single holdout evaluation (architecture.md 3.1: test set touched once).
    X_test, y_test_str = data_loading.load_prepared("test")
    y_test = features.binarize_target(y_test_str)
    test_proba = fitted.predict_proba(X_test)[:, 1]
    holdout = {
        "n_test": int(len(y_test)),
        "pr_auc": train.pr_auc(y_test, test_proba),
        "roc_auc": train.roc_auc(y_test, test_proba),
        "f1_at_threshold": train.f1_at_threshold(y_test, test_proba, threshold),
        "positive_rate": float(y_test.mean()),
    }
    metrics = {
        "final_model": model_name,
        "cv": {k: round(v, 4) for k, v in winner_metrics.items()},
        "threshold": round(threshold, 4),
        "calibration": calibration_summary,
        "holdout": holdout,
        "shap": shap_status,
    }
    data_loading.write_json(config.REPORTS_DIR / "metrics.json", metrics)
    return metrics
