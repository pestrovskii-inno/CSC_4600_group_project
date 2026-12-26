"""CV evaluation, out-of-fold threshold tuning and probability calibration
(architecture.md 4.2)."""

import time

import numpy as np
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

from group_project import config


def make_folds() -> StratifiedKFold:
    """The single folds object shared by every experiment (same seed, same shuffle)."""
    return StratifiedKFold(
        n_splits=config.CV_SPLITS, shuffle=True, random_state=config.SEED
    )


def cross_validate_pipeline(pipeline, X, y, folds) -> dict:
    """Primary metric average_precision, plus f1 and roc_auc, on the shared folds."""
    start = time.perf_counter()
    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=folds,
        scoring={"pr_auc": "average_precision", "f1": "f1", "roc_auc": "roc_auc"},
        n_jobs=1,
    )
    elapsed = time.perf_counter() - start
    return {
        "cv_pr_auc_mean": float(np.mean(scores["test_pr_auc"])),
        "cv_pr_auc_std": float(np.std(scores["test_pr_auc"])),
        "cv_f1": float(np.mean(scores["test_f1"])),
        "cv_roc_auc": float(np.mean(scores["test_roc_auc"])),
        "train_time_s": float(elapsed),
    }


def oof_probabilities(pipeline, X, y, folds) -> np.ndarray:
    """Out-of-fold P(switch) for threshold tuning and calibration."""
    return cross_val_predict(
        pipeline, X, y, cv=folds, method="predict_proba", n_jobs=1
    )[:, 1]


def tune_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Threshold with the highest out-of-fold F1, then frozen (architecture.md 4.2)."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = int(np.nanargmax(f1[:-1]))
    return float(thresholds[best])


def f1_at_threshold(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> float:
    return float(f1_score(y_true, proba >= threshold, zero_division=0))


def pr_auc(y_true: np.ndarray, proba: np.ndarray) -> float:
    return float(average_precision_score(y_true, proba))


def roc_auc(y_true: np.ndarray, proba: np.ndarray) -> float:
    return float(roc_auc_score(y_true, proba))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def compare_calibrators(y_true: np.ndarray, proba: np.ndarray, folds) -> dict:
    """Cross-validated comparison of sigmoid (Platt) and isotonic recalibration.

    Each calibrator is evaluated out-of-fold on the OOF probabilities, so its
    Brier score is not optimistic. Returns CV Brier per method and the fitted
    full-data calibrator for the winner.
    """
    folds_list = list(folds.split(np.zeros(len(y_true)), y_true))
    methods = {}
    for name in ("identity", "sigmoid", "isotonic"):
        briers = []
        for train_idx, val_idx in folds_list:
            calibrator = _fit_calibrator(name, proba[train_idx], y_true[train_idx])
            calibrated = calibrator(proba[val_idx])
            briers.append(brier_score_loss(y_true[val_idx], calibrated))
        methods[name] = {
            "cv_brier": float(np.mean(briers)),
            "calibrator": _fit_calibrator(name, proba, y_true),
        }
    best_name = min(methods, key=lambda m: methods[m]["cv_brier"])
    return {"best": best_name, "methods": methods}


def _fit_calibrator(name: str, proba: np.ndarray, y_true: np.ndarray):
    if name == "identity":
        return lambda p: np.asarray(p, dtype=float)
    if name == "sigmoid":
        model = LogisticRegression()
        model.fit(_logit(proba).reshape(-1, 1), y_true)
        a, b = float(model.coef_[0][0]), float(model.intercept_[0])
        return lambda p, a=a, b=b: (
            1.0 / (1.0 + np.exp(-(a * _logit(np.asarray(p, dtype=float)) + b)))
        )
    model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    model.fit(proba, y_true)
    return lambda p, m=model: np.asarray(
        m.predict(np.asarray(p, dtype=float)), dtype=float
    )


def calibration_table(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> dict:
    """Reliability-curve bins for the calibration plot (architecture.md 4.4)."""
    prob_true, prob_pred = calibration_curve(
        y_true, proba, n_bins=n_bins, strategy="quantile"
    )
    return {
        "brier": float(brier_score_loss(y_true, proba)),
        "n_bins": int(len(prob_true)),
        "bin_mean_predicted": [round(float(v), 6) for v in prob_pred],
        "bin_fraction_positive": [round(float(v), 6) for v in prob_true],
    }


def refit_pipeline(pipeline, X, y):
    """Clone, fit on the full train part, return the fitted pipeline."""
    fitted = clone(pipeline)
    fitted.fit(X, y)
    return fitted
