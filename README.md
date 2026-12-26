# CSC4600 Mini Project — Group 4

AI Job Anxiety & Career Adaptation: predicting career-switching intent and projecting workforce risk from the [Kaggle AI Job Anxiety & Career Adaptation Dataset](https://www.kaggle.com/datasets/hamnamunir/ai-job-anxiety-and-career-adaptation-dataset).

All project deliverables — code, comments, report, slides, dashboard text — are written in English.

| Item | Where |
|---|---|
| Solution design | [`architecture.md`](architecture.md) |
| Dataset | `data/raw/` |
| Report | `report/` (LaTeX) |

## Setup

```sh
uv sync
```

Python 3.14, managed with [uv](https://docs.astral.sh/uv/) only (no pip).

## Pipeline

The raw CSV is not committed. The first notebook downloads it with
[kagglehub](https://github.com/Kaggle/kagglehub) into `data/raw/`, so every
pipeline stage can run right after that cell.

```sh
uv run group-project prepare       # schema validation, stratified 80/20 split, data-quality report
uv run group-project train         # CV model zoo, threshold tuning, baseline artifact
uv run group-project experiments   # 13 logged experiments, improvement path, final model, explanations, holdout eval
uv run group-project project       # weekly series, backtest, 8-week forecast, what-if scenario
```

Artifacts:

| Path | Content |
|---|---|
| `data/prepared/` | stratified train/test parquet splits (gitignored, regenerable) |
| `models/` | fitted pipelines (joblib) + metadata JSON |
| `reports/` | `experiment_log.csv`, `improvement_path.png`, `metrics.json`, `projection.png`, backtest/scenario tables |

Every experiment uses the same `StratifiedKFold(5, shuffle=True, random_state=42)` folds object and the same primary metric (PR-AUC). The holdout test split is evaluated exactly once, at the end of `experiments`.

## Dashboard

```sh
uv run group-project dashboard
```

Streamlit + Plotly, served at http://localhost:8501 (headless; open the URL manually). Equivalent direct form: `uv run streamlit run src/group_project/dashboard/app.py`. Three views — Overview (KPIs, distributions, risk by category), Prediction (risk calculator with calibrated P(switch) and a SHAP why-breakdown, baseline vs final model selector), Projection (44-week history plus the 8-week forecast with 80/95% bands, backtest comparison, reskilling what-if). Sidebar filters (country, industry, income bracket, AI exposure) apply across all views. The dashboard reads the fitted artifacts in `models/` and `reports/` only — nothing is trained at runtime, so run `prepare`/`train`/`experiments`/`project` first on a fresh clone.

## Notebooks

The four notebooks under `notebooks/` drive the whole experiment path and are
meant to run in order (03 produces the fitted pipeline that 04 loads):

1. `01_data_and_preparation.ipynb` — kagglehub download into `data/raw/`, preparation, data quality, stratified split
2. `02_baseline_and_models.ipynb` — CV model zoo, threshold and calibrator, baseline artifact
3. `03_improvement_experiments.ipynb` — the full experiment log, improvement path, efficiency table, explanations, holdout
4. `04_projection_and_scenario.ipynb` — weekly series, method backtest, forecast bands, reskilling what-if

They are committed without execution outputs; run them top to bottom to
reproduce every artifact.

## Tests

```sh
uv run pytest
```

Leakage tests (transformers fitted on fold A only, transform fold B, no target-derived columns) and an end-to-end smoke test on a 200-row sample.

