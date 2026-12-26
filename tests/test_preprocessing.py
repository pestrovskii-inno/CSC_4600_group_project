"""Leakage tests (architecture.md sections 3 and 8): stateful transformers are
fitted on the training fold only, no feature is derived from the target, and
every stateful transformer lives inside the sklearn Pipeline."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from group_project import config, data_loading, features, models, preprocessing, train


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return data_loading.load_raw()


@pytest.fixture(scope="module")
def train_part(raw) -> pd.DataFrame:
    train_df, _ = data_loading.split_train_test(raw)
    return train_df


def _fold_split(train_part: pd.DataFrame):
    """Two stratified folds of the train part, used as fold A and fold B."""
    y = features.binarize_target(train_part[config.TARGET_COLUMN])
    folds = StratifiedKFold(n_splits=2, shuffle=True, random_state=config.SEED)
    split_a, split_b = folds.split(train_part, y)
    return train_part.iloc[split_a[1]].reset_index(drop=True), train_part.iloc[
        split_b[1]
    ].reset_index(drop=True)


def _scaler_mean(pipeline) -> np.ndarray:
    return (
        pipeline.named_steps["preprocessor"]
        .named_transformers_["numeric"]
        .named_steps["scaler"]
        .mean_
    )


def test_stateful_transformers_fit_on_fold_a_only(train_part):
    """The scaler statistics must come from fold A alone, never from fold B."""
    fold_a, fold_b = _fold_split(train_part)
    numeric = list(features.NUMERIC_COLUMNS)

    pipeline_a = preprocessing.build_pipeline(models.model_zoo()["xgboost"])
    pipeline_a.fit(fold_a, features.binarize_target(fold_a[config.TARGET_COLUMN]))
    expected_a = fold_a[numeric].mean().to_numpy()
    assert np.allclose(_scaler_mean(pipeline_a), expected_a)

    # Refitting on fold B gives fold B statistics: the transformer holds no
    # information learned from anything but the data it was fitted on.
    pipeline_b = preprocessing.build_pipeline(models.model_zoo()["xgboost"])
    pipeline_b.fit(fold_b, features.binarize_target(fold_b[config.TARGET_COLUMN]))
    assert np.allclose(_scaler_mean(pipeline_b), fold_b[numeric].mean().to_numpy())
    assert not np.allclose(_scaler_mean(pipeline_a), _scaler_mean(pipeline_b))

    # Fitting on A then transforming B is the cross-validation pattern; it must
    # work and must not incorporate any fold B statistics into the fitted state.
    transformed = pipeline_a.named_steps["preprocessor"].transform(fold_b)
    assert transformed.shape[0] == len(fold_b)
    assert np.isfinite(transformed).all()


def test_transform_of_fold_b_is_independent_of_fold_b_values(train_part):
    """Changing fold B feature values must not change the fitted state used to
    transform it: the output reflects fold A statistics only."""
    fold_a, fold_b = _fold_split(train_part)
    preprocessor = preprocessing.build_preprocessor().fit(fold_a)
    baseline = preprocessor.transform(fold_b)

    shifted = fold_b.copy()
    first_numeric = features.NUMERIC_COLUMNS[0]
    shifted[first_numeric] = shifted[first_numeric] + 1000.0
    retransformed = preprocessor.transform(shifted)

    column = list(preprocessor.get_feature_names_out()).index(
        f"numeric__{first_numeric}"
    )
    # The shifted column standardises to a large z-score offset by
    # 1000 / std(fold A); every other column, whose transform depends only on
    # fold A state, is unchanged.
    scaler = preprocessor.named_transformers_["numeric"].named_steps["scaler"]
    numeric_index = list(features.NUMERIC_COLUMNS).index(first_numeric)
    expected = baseline[:, column] + 1000.0 / scaler.scale_[numeric_index]
    assert np.allclose(retransformed[:, column], expected)
    other = [i for i in range(baseline.shape[1]) if i != column]
    assert np.allclose(retransformed[:, other], baseline[:, other])


def test_fit_output_identical_with_or_without_target(train_part):
    """The preprocessor never sees the target: fitting with or without a target
    vector attached produces identical transformations."""
    fold_a, fold_b = _fold_split(train_part)
    y = features.binarize_target(fold_a[config.TARGET_COLUMN])

    with_target = preprocessing.build_preprocessor().fit(fold_a, y)
    without_target = preprocessing.build_preprocessor().fit(fold_a)

    assert np.array_equal(
        with_target.transform(fold_b), without_target.transform(fold_b)
    )


def test_unknown_categories_in_fold_b_are_ignored(train_part):
    """A category that appears only in fold B must not break the transform
    (OneHotEncoder handle_unknown='ignore') and must not create NaNs."""
    fold_a, fold_b = _fold_split(train_part)
    fold_a = fold_a[fold_a["coping_mechanism"] != "No Coping Strategy"].reset_index(
        drop=True
    )
    fold_b = fold_b.copy()
    fold_b.loc[0, "coping_mechanism"] = "Brand New Category"

    pipeline = preprocessing.build_pipeline(models.model_zoo()["xgboost"])
    pipeline.fit(fold_a, features.binarize_target(fold_a[config.TARGET_COLUMN]))
    transformed = pipeline.named_steps["preprocessor"].transform(fold_b)
    assert np.isfinite(transformed).all()


def test_no_target_date_or_id_in_feature_columns():
    """Feature specification excludes the target, survey_date and respondent_id."""
    excluded = {config.TARGET_COLUMN, config.DATE_COLUMN, config.ID_COLUMN}
    assert not excluded & set(features.feature_columns())
    assert set(features.feature_columns()) == (
        set(features.NUMERIC_COLUMNS)
        | set(features.ORDINAL_COLUMNS)
        | set(features.NOMINAL_COLUMNS)
    )


def test_preprocessor_inputs_are_exactly_the_feature_columns(train_part):
    """The ColumnTransformer selects only declared feature columns."""
    X = train_part[features.feature_columns()]
    preprocessor = preprocessing.build_preprocessor()
    selected = []
    for _, _, columns in preprocessor.transformers:
        if isinstance(columns, list):
            selected.extend(columns)
    assert sorted(selected) == sorted(features.feature_columns())
    preprocessor.fit(X)


def test_platform_normalizer_merges_both_missing_representations():
    """NaN and the literal 'None' both mean 'no platform' and become one category."""
    frame = pd.DataFrame(
        {
            "reskilling_platform": ["Coursera/Udemy", None, "None", "Company Training"],
        }
    )
    normalized = preprocessing.normalize_nominal(frame)
    assert set(normalized["reskilling_platform"]) == {
        "Coursera/Udemy",
        "Company Training",
        preprocessing.NO_PLATFORM,
    }


def test_ordinal_encoding_preserves_declared_order():
    """Ordinal columns encode Low < ... < High in ascending integer codes."""
    frame = pd.DataFrame(
        {
            "income_bracket": ["Low", "Lower-Middle", "Middle", "Upper-Middle", "High"],
            "education_level": [
                "High School",
                "Vocational/Diploma",
                "Bachelor's",
                "Master's",
                "PhD",
            ],
            "ai_exposure_at_work": ["Low", "Low", "Medium", "Medium", "High"],
        }
    )
    encoder = preprocessing._ordinal_encoder()
    codes = encoder.fit_transform(frame)
    assert codes[0, 0] < codes[1, 0] < codes[2, 0] < codes[3, 0] < codes[4, 0]
    assert codes[0, 2] < codes[2, 2] < codes[4, 2]


def test_every_stateful_transformer_lives_inside_the_pipeline():
    """Structure check: the outer pipeline is preprocessor + model, and each
    ColumnTransformer branch is itself a Pipeline (so CV refits it per fold)."""
    pipeline = preprocessing.build_pipeline(models.model_zoo()["random_forest"])
    assert [name for name, _ in pipeline.steps] == ["preprocessor", "model"]
    preprocessor = pipeline.named_steps["preprocessor"]
    for name, branch, columns in preprocessor.transformers:
        if name == "remainder":
            assert columns == "drop"
            continue
        branch_names = [step_name for step_name, _ in branch.steps]
        assert any(
            step in branch_names
            for step in ("imputer", "scaler", "encoder", "normalize")
        )


def test_binarize_target_maps_yes_no(train_part):
    y = features.binarize_target(train_part[config.TARGET_COLUMN])
    assert set(np.unique(y)) == {0, 1}
    with pytest.raises(ValueError):
        features.binarize_target(pd.Series(["Yes", "Maybe"]))


def test_shared_folds_object_is_deterministic(train_part):
    """The experiment protocol depends on make_folds() producing identical
    splits on every call (same seed, same shuffle)."""
    y = features.binarize_target(train_part[config.TARGET_COLUMN])
    first = list(train.make_folds().split(train_part, y))
    second = list(train.make_folds().split(train_part, y))
    assert all(
        np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        for a, b in zip(first, second)
    )
