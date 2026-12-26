"""Model zoo: floor baseline, the required technique families and builders
for tuned variants (architecture.md 4.1)."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from group_project import config

RANDOM_FOREST_PARAMS = {
    "n_estimators": 300,
    "class_weight": "balanced",
    "random_state": config.SEED,
    "n_jobs": -1,
}

XGBOOST_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.1,
    "max_depth": 4,
    "scale_pos_weight": config.SCALE_POS_WEIGHT,
    "random_state": config.SEED,
    "n_jobs": -1,
    "tree_method": "hist",
    "eval_metric": "logloss",
}


def model_zoo() -> dict[str, object]:
    """Name -> unfitted estimator. Order defines the E0-E4 experiment sequence."""
    return {
        "dummy_majority": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=config.SEED
        ),
        "decision_tree": DecisionTreeClassifier(
            class_weight="balanced",
            min_samples_leaf=10,
            random_state=config.SEED,
        ),
        "random_forest": RandomForestClassifier(**RANDOM_FOREST_PARAMS),
        "xgboost": XGBClassifier(**XGBOOST_PARAMS),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            random_state=config.SEED
        ),
    }


def tuned_random_forest(params: dict) -> RandomForestClassifier:
    return RandomForestClassifier(**{**RANDOM_FOREST_PARAMS, **params})


def tuned_xgboost(params: dict) -> XGBClassifier:
    return XGBClassifier(**{**XGBOOST_PARAMS, **params})
