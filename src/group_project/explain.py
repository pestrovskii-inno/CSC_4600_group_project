"""Global and group-level explanations for the final model (architecture.md 4.4):
permutation importance, SHAP summary, fairness slices, calibration artifacts."""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance as sklearn_permutation_importance

from group_project import config, data_loading, train

N_REPEATS = 5
SHAP_SAMPLE = 400
SLICE_COLUMNS = ("country", "income_bracket", "gender")


def permutation_importance_table(fitted_pipeline, X, y) -> pd.DataFrame:
    """Permutation importance (PR-AUC drop) of the fitted pipeline on the train part."""
    result = sklearn_permutation_importance(
        fitted_pipeline,
        X,
        y,
        scoring="average_precision",
        n_repeats=N_REPEATS,
        random_state=config.SEED,
        n_jobs=1,
    )
    table = (
        pd.DataFrame(
            {
                "feature": X.columns,
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    table["importance_mean"] = table["importance_mean"].round(6)
    table["importance_std"] = table["importance_std"].round(6)
    table.to_csv(config.REPORTS_DIR / "permutation_importance.csv", index=False)
    return table


def shap_summary(fitted_pipeline, X) -> dict:
    """SHAP values of the model step on transformed data; bar summary artifact.

    Returns a status dict stored in the model metadata. Tree models supported
    by shap's TreeExplainer (XGBoost, RandomForest) produce the summary; other
    model families fall back to permutation importance, which is always computed.
    """
    import shap

    model = fitted_pipeline.named_steps["model"]
    family = type(model).__name__
    if family not in ("XGBClassifier", "RandomForestClassifier"):
        return {
            "status": "skipped",
            "reason": f"{family} not handled by TreeExplainer; permutation importance covers global effects",
        }

    rng = np.random.RandomState(config.SEED)
    sample = X.sample(min(SHAP_SAMPLE, len(X)), random_state=rng)
    transformed = fitted_pipeline.named_steps["preprocessor"].transform(sample)
    feature_names = fitted_pipeline.named_steps["preprocessor"].get_feature_names_out()

    try:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(transformed)
    except Exception as error:  # shap/version-specific gaps must not break the run
        return {
            "status": "skipped",
            "reason": f"TreeExplainer failed: {type(error).__name__}: {error}",
        }

    if isinstance(values, list):  # per-class list (sklearn trees)
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:  # (n_samples, n_features, n_classes)
        values = values[:, :, 1]

    importance = (
        pd.DataFrame(
            {"feature": feature_names, "mean_abs_shap": np.abs(values).mean(axis=0)}
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance.to_csv(config.REPORTS_DIR / "shap_importance.csv", index=False)
    _plot_shap_bar(importance, family)
    return {"status": "ok", "model_family": family, "n_sample_rows": int(len(sample))}


def _plot_shap_bar(importance: pd.DataFrame, family: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#4c78a8")
    ax.set_xlabel("mean |SHAP value|")
    ax.set_title(f"SHAP global importance (top 15, {family})")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "shap_summary.png", dpi=150)
    plt.close(fig)


def fairness_slices(
    fitted_pipeline, X, y, oof_proba: np.ndarray, threshold: float
) -> pd.DataFrame:
    """PR-AUC / F1 / rates per country, income bracket and gender, from OOF predictions.

    Slice PR-AUC is noisy for small groups (~20 positives per country); the CSV
    reports sample sizes next to every score so the report can say so honestly.
    """
    records = []
    frame = X.assign(_y=y, _proba=oof_proba)
    for column in SLICE_COLUMNS:
        for value, group in frame.groupby(column, observed=True):
            y_true = group["_y"].to_numpy()
            proba = group["_proba"].to_numpy()
            records.append(
                {
                    "slice_column": column,
                    "slice_value": value,
                    "n": int(len(group)),
                    "n_positive": int(y_true.sum()),
                    "actual_positive_rate": round(float(y_true.mean()), 4),
                    "mean_predicted_proba": round(float(proba.mean()), 4),
                    "pr_auc": round(train.pr_auc(y_true, proba), 4)
                    if y_true.min() == 0 and y_true.max() == 1
                    else np.nan,
                    "f1_at_threshold": round(
                        train.f1_at_threshold(y_true, proba, threshold), 4
                    ),
                }
            )
    table = pd.DataFrame(records)
    table.to_csv(config.REPORTS_DIR / "fairness.csv", index=False)
    return table


def calibration_artifacts(
    y: np.ndarray, oof_proba: np.ndarray, calibration_summary: dict
) -> None:
    """Reliability curve + Brier summary of the out-of-fold probabilities."""
    table = train.calibration_table(y, oof_proba)
    payload = {
        "oof_brier_raw": table["brier"],
        "n_bins": table["n_bins"],
        "bin_mean_predicted": table["bin_mean_predicted"],
        "bin_fraction_positive": table["bin_fraction_positive"],
        **calibration_summary,
    }
    data_loading.write_json(config.REPORTS_DIR / "calibration.json", payload)
    _plot_calibration(table)


def _plot_calibration(table: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="grey",
        linewidth=1,
        label="perfectly calibrated",
    )
    ax.plot(
        table["bin_mean_predicted"],
        table["bin_fraction_positive"],
        marker="o",
        color="#4c78a8",
        label="out-of-fold",
    )
    ax.set_xlabel("mean predicted P(switch)")
    ax.set_ylabel("observed positive fraction")
    ax.set_title(f"Calibration, OOF Brier={table['brier']:.4f}")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "calibration.png", dpi=150)
    plt.close(fig)
