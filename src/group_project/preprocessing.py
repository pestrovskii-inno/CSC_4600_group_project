"""Leakage-free preprocessor: one ColumnTransformer per architecture.md 3.2.

Every stateful transformer (imputer, scaler, encoder) lives inside the
ColumnTransformer pipelines, so cross-validation refits them on each
training fold only.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

from group_project import features

NO_PLATFORM = "None/No platform"


def normalize_nominal(frame: pd.DataFrame) -> pd.DataFrame:
    """Merge the two representations of 'no reskilling platform' into one category.

    The raw file stores the value as the literal string "None"; pandas reads it
    as NaN. Both mean the same absence, so both map to one explicit category.
    Stateless transform, therefore leakage-free.
    """
    frame = frame.copy()
    column = "reskilling_platform"
    if column in frame.columns:
        values = frame[column].astype(object)
        missing = values.isna() | values.isin(["None", "none", "NONE"])
        values[missing] = NO_PLATFORM
        frame[column] = values
    return frame


def _ordinal_encoder() -> OrdinalEncoder:
    categories = [features.ORDINAL_CATEGORY_ORDER[c] for c in features.ORDINAL_COLUMNS]
    return OrdinalEncoder(
        categories=categories,
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )


def build_preprocessor(exclude_proxies: bool = False) -> ColumnTransformer:
    """ColumnTransformer over the classification feature columns."""
    nominal = [
        c
        for c in features.NOMINAL_COLUMNS
        if c not in features.PROXY_COLUMNS or not exclude_proxies
    ]
    numeric = list(features.NUMERIC_COLUMNS)
    ordinal = list(features.ORDINAL_COLUMNS)

    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    ordinal_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", _ordinal_encoder()),
        ]
    )
    nominal_pipeline = Pipeline(
        [
            (
                "normalize",
                FunctionTransformer(normalize_nominal, feature_names_out="one-to-one"),
            ),
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric),
            ("ordinal", ordinal_pipeline, ordinal),
            ("nominal", nominal_pipeline, nominal),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_pipeline(estimator, exclude_proxies: bool = False) -> Pipeline:
    """Full sklearn Pipeline: preprocessor step + model step."""
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(exclude_proxies=exclude_proxies)),
            ("model", estimator),
        ]
    )


def transformed_feature_names(pipeline: Pipeline) -> np.ndarray:
    """Output feature names of the fitted preprocessor step."""
    return pipeline.named_steps["preprocessor"].get_feature_names_out()
