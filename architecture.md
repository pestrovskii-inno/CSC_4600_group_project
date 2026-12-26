# Architecture & Solution Design

**CSC4600 Data Mining — Mini Project (25%) — Group 4**
**Dataset:** [AI Job Anxiety & Career Adaptation Dataset](https://www.kaggle.com/datasets/hamnamunir/ai-job-anxiety-and-career-adaptation-dataset) (Kaggle, 4,000 respondents × 27 columns, Sep 2025 – Jun 2026)

All project deliverables — code, comments, report, slides, dashboard text — are written in English.

> Status: solution design. All numbers marked *(preliminary)* come from quick validation runs on the raw data and will be reproduced through the official pipeline.

---

## 1. Problem definition

### 1.1 Stakeholder

**Director of Workforce Planning & L&D** at a multinational with employees across 20 countries and 12 industries (mirrors the dataset coverage). The stakeholder must decide where to invest in reskilling programs and mental-health support, and how the share of employees at risk of leaving the company will evolve.

### 1.2 Questions

| # | Type | Question | Target |
|---|------|----------|--------|
| Q1 | **Prediction** (classification) | Which professionals are likely to switch careers within the next 2 years? | `likely_to_switch_career_next_2yrs` (Yes/No, 10.0% positive) |
| Q2 | **Projection** (time series) | How will the weekly share of employees at career-switch risk evolve over the next 8 weeks? | weekly share of `Yes` aggregated from `survey_date` (44 weekly points) |

### 1.3 Success metrics

| Area | Metric | Baseline | Target |
|------|--------|----------|--------|
| Prediction | PR-AUC (average precision), 5-fold CV | 0.100 (majority dummy) | **≥ 0.35** *(preliminary best model: 0.295)* |
| Prediction | F1 (positive class), threshold-tuned | 0.000 (dummy) | **≥ 0.40** *(preliminary best: 0.344)* |
| Projection | RMSE vs naive forecast on last 8 weeks | naive RMSE | **beat naive** + 80/95% intervals with calibrated coverage |
| Dashboard | 3 working views, filters + scenario selector live | — | demo runs without retraining |

PR-AUC is the primary metric because of the 10/90 class imbalance; ROC-AUC and F1 are reported as secondary.

---

## 2. Dataset & data-quality findings

### 2.1 Source and compliance with the brief

| Requirement | Minimum | This dataset | Status |
|---|---|---|---|
| Different from pair-assignment data | yes | to be confirmed by the group | ☐ action item |
| Size | ≥ 3,000 records, ≥ 10 attributes | 4,000 × 27 | ✓ |
| Target for prediction | clear class label or numeric | binary class label (Yes/No) | ✓ |
| Time dimension | ≥ 24 time points | `survey_date`: Sep 2025 – Jun 2026 → **10 months but 44 weeks** | ✓ on weekly granularity (see §5.1) |
| Source | public, citable | Kaggle, citable URL; dataset README recommends CC0 | ✓ (verify license page) |
| Privacy | no personal identifiers | synthetic data, no PII | ✓ |

**Known caveats (must be disclosed in the report):**

1. **The data is synthetic** ("realistic, literature-inspired correlations", per the dataset README). It is valid for methodology demonstration, but the report must state this and frame conclusions as *methodological*, not real-world findings.
2. **The dataset README claims "no missing values" — this is false.** `reskilling_platform` has 831 NaN (20.8%) *and* a literal string `"None"` — two representations of the same absence. Our own data-quality audit is evidence of independent verification.
3. **The series is stationary.** No numeric feature has a significant Spearman correlation with date (all p ≥ 0.05); monthly target share oscillates 8.6–11.6% with no trend. The projection is therefore a *stable-share + uncertainty* story; the decision value sits in the what-if scenario (§5.4). An optional external-data extension is described in §5.5.

### 2.2 Schema (27 columns)

| Group | Columns | Role |
|---|---|---|
| Identifier | `respondent_id` | **dropped** (no predictive value, PII-shaped) |
| Demographics | `age`, `gender`, `country` (20), `education_level`, `years_experience`, `industry` (12), `remote_work_status`, `income_bracket` | features |
| AI exposure | `ai_exposure_at_work`, `ai_tools_used_count`, `job_ai_replaceability_score`, `perceived_ai_threat_level` | features |
| Well-being | `ai_anxiety_score`, `stress_level`, `burnout_score`, `sleep_hours_avg`, `job_satisfaction`, `job_security_confidence`, `mental_health_support_access` | features |
| Behavior | `reskilling_hours_per_month`, `reskilling_platform`, `social_media_ai_news_hours_per_week`, `coping_mechanism`, `open_to_ai_collaboration` | features |
| **Target** | `likely_to_switch_career_next_2yrs` (Yes 401 / No 3,599) | classification target |
| **Time** | `survey_date` (2025-09-01 … 2026-06-29) | projection aggregation; **excluded from classification features** (§3.2) |

### 2.3 Preliminary EDA findings (drive design decisions)

- **Imbalance 10.0% positive** → PR-AUC primary, `class_weight="balanced"`, threshold tuning, SMOTE ablation experiment.
- **Signal is real but moderate.** 5-fold stratified CV *(preliminary)*:

  | Model | PR-AUC | F1 | ROC-AUC |
  |---|---|---|---|
  | Dummy (majority) | 0.100 ± 0.001 | 0.000 | 0.500 |
  | LogisticRegression (balanced) | 0.272 ± 0.035 | 0.344 ± 0.014 | 0.782 |
  | RandomForest (balanced) | 0.295 ± 0.027 | 0.259 ± 0.037 | 0.798 |
  | HistGradientBoosting | 0.269 ± 0.029 | 0.135 ± 0.048 | 0.770 |

  Tree ensembles win on ranking (PR-AUC/ROC-AUC), logistic regression on F1 at default threshold → threshold tuning and calibration are first-class experiments, not afterthoughts.
- **Top predictors** (RF importance / mutual information agree): `ai_anxiety_score`, `burnout_score`, `job_ai_replaceability_score`, `job_satisfaction`, `stress_level`, `perceived_ai_threat_level`. Demographics (`country`, `gender`) are weak → fairness analysis will likely show near-uniform performance across groups (a positive responsible-DM result to report).
- **No duplicates** (0 duplicated ids, 0 duplicated rows). No weekday effect in the target.
- **Proxy-leakage audit:** `coping_mechanism = "Career Change Planning"` → 13.4% Yes vs 10.0% base; `open_to_ai_collaboration = "No"` → 13.5% Yes. Both are *weak* associations, not deterministic proxies → features are kept, but a drop-ablation experiment (§4.4, E10) documents the effect and the report discloses the risk.

---

## 3. Pre-processing pipeline (leakage-free)

### 3.1 Split strategy

- **Classification:** stratified 80/20 train+val / test holdout (`random_state=42`). **All** tuning, selection and ensembling happen inside 5-fold `StratifiedKFold(shuffle=True, random_state=42)` on the train part; the test set is touched once, at the very end.
- **Projection:** time-ordered data only; rolling-origin validation (§5.3). No random split for the time series.

### 3.2 Steps (implemented as one sklearn `ColumnTransformer` inside every `Pipeline`)

| Step | Decision | Justification |
|---|---|---|
| Drop `respondent_id` | remove | identifier, no signal |
| Exclude `survey_date` from classification features | remove | the target is a stated 2-year intent; date is not a causal driver and including it invites temporal leakage. Date is used **only** for projection aggregation |
| `reskilling_platform` NaN → category `"None/No platform"` | merge with literal `"None"` | both encode "no platform used"; one explicit category beats imputation. Documented as a data-quality fix |
| Ordinal mapping: `income_bracket` (Low→High), `education_level`, `ai_exposure_at_work` (Low→High) | integer codes | natural order; one-hot would add 13 columns for an ordered variable |
| One-hot: `gender`, `country`, `industry`, `remote_work_status`, `reskilling_platform`, `mental_health_support_access`, `coping_mechanism`, `open_to_ai_collaboration` | `OneHotEncoder(handle_unknown="ignore")` | nominal categories |
| Numeric: median imputation + `StandardScaler` | inside pipeline | imputer/scaler fit on train folds only |
| Categorical: most-frequent imputation | inside pipeline | safety net (only `reskilling_platform` had missingness) |
| Target binarization: `Yes→1`, `No→0` | explicit | — |

**Leakage controls (verified by tests, §7):**

1. Every stateful transformer (imputer, scaler, encoder) lives **inside** the `Pipeline` → fitted per CV fold, never on the full dataset.
2. No feature is computed from the target or from post-outcome information.
3. Proxy audit (§2.3) + drop-ablation experiment keep the `coping_mechanism` / `open_to_ai_collaboration` question honest.
4. PCA (extraction experiment) is fitted **inside** the pipeline as well.

---

## 4. Prediction modelling

### 4.1 Baseline + techniques (≥ 3 from Chapter 6)

| Model | Technique family | Notes |
|---|---|---|
| Dummy (majority) | — | floor baseline |
| LogisticRegression (`class_weight="balanced"`) | linear | interpretable baseline |
| DecisionTreeClassifier | single tree | overfitting reference |
| RandomForestClassifier | **bagging** | ensemble #1 |
| XGBoost / LightGBM / HistGradientBoosting | **boosting** | ensemble #2 (XGBoost primary, HistGB as sklearn-native fallback) |
| SVM (RBF) or kNN | margin / instance-based | 4th technique, optional if time permits |

### 4.2 Evaluation protocol

- `StratifiedKFold(5, shuffle=True, random_state=42)` — **the same folds object for every experiment** (required by the brief: one change at a time, same folds).
- Scoring: `average_precision` (primary), `f1`, `roc_auc`.
- Class imbalance handled by `class_weight="balanced"`; SMOTE tested as an experiment (E9), never silently.
- Decision threshold optimized on out-of-fold predictions (max F1), then frozen; probability calibration (sigmoid/isotonic) tested as an experiment.
- Final model refit on full train part, evaluated **once** on the holdout test set.

### 4.3 Chapter 7 improvement experiments (all four areas, ≥ 8 logged runs)

Planned experiment log (each row = one change from previous best, same folds, same metric):

| ID | Area | Change | Expected evidence |
|----|------|--------|-------------------|
| E0 | — | Dummy baseline | PR-AUC 0.100 |
| E1 | — | LogReg balanced | first real model |
| E2 | — | Decision tree | single-tree reference |
| E3 | — | RandomForest balanced | bagging step |
| E4 | — | XGBoost (default) | boosting step |
| E5 | 1 Tuning | RandomizedSearchCV on RF/XGB (depth, lr, subsample, colsample) | search space + best params + Δ score |
| E6 | 1 Tuning | **Optuna** (Bayesian, TPE, 50–100 trials, inside CV) on the best booster | best settings + Δ score |
| E7 | 2 Selection | Mutual-information filter (top-k, k swept) | features-vs-score curve |
| E8 | 2 Selection | Embedded: L1 (LogisticRegressionCV) / tree-importance / RFE | chosen feature set + why |
| E9 | 2 Extraction | PCA inside pipeline (variance swept) | components-vs-score |
| E10 | 2/audit | Drop `coping_mechanism` + `open_to_ai_collaboration` (proxy audit) | Δ PR-AUC → keeps the leakage story honest |
| E11 | 3 Combination | Voting / stacking classifier (RF + XGB + LogReg, meta-learner on OOF) | ensemble vs best single, spread across folds |
| E12 | 3 Combination (optional) | KMeans worker personas (k=4) as an added feature, or per-cluster models | cross-function combination |
| E13 | 4 Efficiency | Timing/size table for the top-3 candidates | training time, prediction latency/record, model size; final choice rationale |

Negative results are kept in the log (the brief explicitly allows them). Output artifacts:

- `reports/experiment_log.csv` — columns: `exp_id, change, cv_pr_auc_mean, cv_pr_auc_std, cv_f1, train_time_s, kept, notes`.
- `reports/improvement_path.png` — score from E0/E1 to final model, one step per accepted change.

### 4.4 Final model explanation & responsible use

- Permutation importance (global) + SHAP summary and dependence plots for the top features (anxiety, burnout, replaceability expected to dominate).
- Fairness slice: PR-AUC/F1 per `country`, `income_bracket`, `gender` → report disparities if any (Chapter 8 checklist input).
- Calibration plot for the probabilities used in the dashboard risk calculator.

---

## 5. Projection

### 5.1 Time aggregation — why weekly

| Granularity | Points | Meets "≥ 24 time points"? |
|---|---|---|
| Monthly (Sep 2025 – Jun 2026) | 10 | ✗ |
| **Weekly (ISO weeks)** | **44** | **✓** |

The series projected is the **weekly share of respondents answering `Yes`** (≈ 91 responses/week → ≈ 9 positives/week; binomial noise is real, so smoothing + prediction intervals matter). Secondary series for the dashboard: weekly mean `ai_anxiety_score` and weekly response count (volume check).

### 5.2 Series characterization (honest description)

- Trend: none detected (flat ~10.0%, weekly std 0.027).
- Seasonality: none detectable in < 12 months of data; tested and reported as a negative finding.
- Consequence: the projection model will mostly produce a **stable forecast with uncertainty bands** — this is the correct, honest result for this data, and the rubric's "trend and season described" is satisfied by describing *what is there and what is not*, with statistical evidence.

### 5.3 Two methods + validation on recent periods

| Method | Model | Why |
|---|---|---|
| M1 | Holt damped-trend exponential smoothing (`statsmodels.ExponentialSmoothing`) | robust default for short, noisy, trend-less series |
| M2 | SARIMA (order chosen by AIC on the training window) or linear-trend + AR residuals | different assumption set → genuine method comparison |
| Benchmarks | naive (last value), mean-of-history | every projection must beat these or the claim is dropped |

- **Validation:** rolling-origin backtest — train on weeks 1…t, forecast t+1…t+4, step forward; final validation window = **last 8 weeks** (the "most recent periods" the brief requires).
- **Metrics:** MAE, RMSE vs benchmarks; 80%/95% prediction-interval coverage.
- **Output:** 8-week forecast with interval bands → `reports/projection.png`, error table in the report.

### 5.4 What-if scenario (decision value)

**Reskilling intervention scenario**, computed with the *final classifier* (cross-function combination):

1. Take the holdout population or a filtered segment.
2. Counterfactually raise `reskilling_hours_per_month` by +5 / +10 h (and optionally switch `coping_mechanism` to "Active Upskilling").
3. Re-score → Δ predicted switch-share vs the factual population.
4. Rendered in the dashboard as a scenario line on the projection view and as a table in the report.

This turns a flat series into an actionable answer: *"investing X hours/month of reskilling in segment S lowers predicted career-switch risk by Y pp."*

### 5.5 Optional extension (needs lecturer approval before modelling starts)

If the lecturer judges 44 weekly points too thin for "trend or season", combine a **public external monthly series with ≥ 24 points** (the brief explicitly allows multi-source data): DOSM / data.gov.my labour-market statistics or a Google Trends "AI layoffs" weekly index. The survey then supplies the scenario layer and cross-validation of the relationship. **Risk:** external-API flakiness (pytrends) → only take this path if a static CSV source is confirmed before modelling starts.

---

## 6. Dashboard (Streamlit + Plotly)

Stack choice rationale: the course permits Streamlit; the whole project is already Python/uv → one runtime, artifacts shared with modelling code, easy live demo. (Power BI/Tableau would duplicate the ETL.)

### 6.1 Three views

| View | Content | Interactivity |
|---|---|---|
| **Overview** | KPI cards (responses, switch share, top-3 risk segments); distributions; risk by country/industry/income/AI-exposure | filters: multi-select `country`, `industry`, `income_bracket`, `ai_exposure_at_work` (apply to all views) |
| **Prediction** | risk calculator (profile form → P(switch) + calibrated band + SHAP waterfall "why"); global feature importance; segment risk table | model selector (baseline vs final); threshold slider |
| **Projection** | historical weekly share + 8-week forecast with 80/95% bands; M1 vs M2 comparison; backtest error table | **scenario selector**: reskilling-hours slider (+5/+10) → scenario line; segment picker |

### 6.2 Data flow

```
raw CSV ──> prepare ──> models/*.joblib + reports/*.{csv,png,json}
                              │
                     dashboard reads artifacts only
                     (no training at runtime; @st.cache_data)
```

---

## 7. Repository layout & tooling

```
group_project/
├── architecture.md            ← this document
├── task.md
├── pyproject.toml / uv.lock
├── README.md                  ← how to run (Group 4; English)
├── data/
│   ├── raw/                   ai_job_displacement_anxiety_dataset.csv — downloaded by notebook 01 via kagglehub, not committed
│   └── prepared/              pipeline outputs (parquet/csv)
├── models/                    fitted pipelines + metadata (joblib), gitignored if >10 MB
├── reports/                   experiment_log.csv, improvement_path.png, projection.png, metrics.json
├── notebooks/                 EDA + experiment notebooks (outputs kept for the code zip)
├── src/group_project/
│   ├── config.py              paths, seeds, constants (single source of truth)
│   ├── data_loading.py        raw CSV → DataFrame + schema validation
│   ├── preprocessing.py       ColumnTransformer/Pipeline builders (§3)
│   ├── features.py            ordinal maps, feature groups
│   ├── models.py              model zoo (baseline, techniques, ensembles)
│   ├── train.py               CV evaluation, threshold tuning, calibration
│   ├── experiments.py         E0–E13 runner → experiment_log.csv + improvement path
│   ├── explain.py             permutation importance, SHAP, fairness slices
│   ├── projection.py          weekly aggregation, M1/M2, backtest, scenario
│   ├── dashboard/
│   │   ├── app.py             Streamlit entry (uv run group-project dashboard)
│   │   └── views/{overview,prediction,projection}.py
│   └── cli.py                 subcommands: prepare | train | experiments | project | dashboard
└── tests/
    ├── test_preprocessing.py  leakage tests: fit-on-fold-A, transform-on-fold-B; no target-derived columns
    └── test_pipeline.py       end-to-end smoke test on a 200-row sample
```

**CLI:** `uv run group-project prepare` → `train` → `experiments` → `project` → `dashboard`. The existing `[project.scripts] group-project` entry point is extended, not replaced.

**Dependencies (verified resolvable on Python 3.14 — the project's `requires-python`):**

```sh
uv add pandas numpy scikit-learn xgboost optuna imbalanced-learn shap statsmodels \
      streamlit plotly matplotlib joblib pyarrow
uv add --dev pytest
```

Checked 2026-12-26: full stack (incl. xgboost 3.5.0, shap, optuna, statsmodels, streamlit) resolves for py3.14. Fallback if a wheel is missing on a teammate's machine: Python 3.12/3.13 in `.python-version`.

---

## 8. Testing & evaluation (step 5 of the brief)

- **Against success metrics:** final holdout PR-AUC/F1 vs §1.3 targets; projection RMSE vs naive; dashboard live-check list (3 views, filters, scenario selector).
- **Chapter 8 responsible-DM checklist (applied honestly):**
  - Synthetic data disclosed in report + dashboard footer.
  - No PII; PDPA-safe (data never leaves the repo; nothing is uploaded to public dashboards).
  - Proxy-leakage audit + ablation (E10) reported, including if the result is unflattering.
  - Fairness slices by country/income/gender; disparities reported if found.
  - Stated intent ≠ observed behaviour; stationary synthetic series → conclusions are methodological.
- **Engineering:** `pytest` leakage + smoke tests in CI-able form; notebooks rerunnable top-to-bottom (`uv run`); seeds fixed everywhere (`random_state=42`).

---

## 9. Team roles & phasing

### 9.1 Roles (six)

| Role | Owns |
|---|---|
| **Implementation & data analysis** | pre-processing pipeline, prediction modelling, improvement experiments, projection (§3–§5) |
| **Dashboard** | Streamlit dashboard: three views, filters, scenario selector (§6) |
| **Report** | LaTeX report in plain, human-sounding English; no bracketed asides or explanations, no cross-references to this document, no milestone names, no illustrative examples |
| **QA & numbers** | tests, verification of every reported number, consistency of figures across report, dashboard and code |
| **Artifact hygiene** | submission cleanliness: no scratch files, caches, dead notebook outputs, oversized binaries |
| **Text hygiene** | no junk comments, no correction-style comments (no "fixed", "updated", "was X"), no leftovers in text fields |

### 9.2 Phasing

| Phase | Deliverable | Lead | Built from |
|---|---|---|---|
| Foundation | clean data, leakage-free pipeline, baseline and first models, first projection | implementation & data analysis | §3, §4.3, §5.3 |
| Depth | full experiment log, tuned final model, explainability, dashboard, 8-week projection with scenarios | implementation & data analysis + dashboard | §4.3–§4.4, §5, §6 |
| Submission | report, slides, code zip, dashboard link, data + README | report + all | §1–§8 artifacts |

---

## 10. Risks & mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| Flat projection series looks "too easy" | high | honest characterization (§5.2) + interval calibration + what-if scenario as the decision payload; optional external-series extension (§5.5) |
| Weekly series noisy (~9 positives/week) | high | prediction intervals, damped-trend method, benchmark comparison; report binomial CI on shares |
| Class imbalance caps F1 | medium | PR-AUC primary, threshold tuning, class weights, SMOTE ablation (E9) |
| `coping_mechanism` proxy suspicion at Q&A | medium | pre-empted by E10 ablation + written audit (§2.3) |
| Python 3.14 wheel gaps on some machines | low | stack verified (§7); fallback `.python-version` = 3.12 |
| Kaggle auth for data download | low | notebook 01 downloads the dataset via kagglehub into `data/raw/`; the CSV is gitignored |
| Synthetic-data criticism | certain (it is what it is) | upfront disclosure + methodological framing; the brief only requires "public and citable" |

---

## 11. References

1. Hamnamunir. *AI Job Anxiety & Career Adaptation Dataset.* Kaggle. https://www.kaggle.com/datasets/hamnamunir/ai-job-anxiety-and-career-adaptation-dataset
2. Course chapters 4 (pre-processing), 6 (techniques), 7 (improvement experiments), 8 (responsible data mining) — per `task.md`.
3. scikit-learn User Guide (pipelines, model evaluation, permutation importance). https://scikit-learn.org/stable/user_guide.html
4. XGBoost documentation. https://xgboost.readthedocs.io/
5. Optuna — A Hyperparameter Optimization Framework. https://optuna.org/
6. statsmodels: ExponentialSmoothing / SARIMAX. https://www.statsmodels.org/stable/index.html
7. SHAP — A unified approach to interpreting model predictions. https://shap.readthedocs.io/
8. Streamlit documentation. https://docs.streamlit.io/
9. imbalanced-learn (SMOTE). https://imbalanced-learn.org/
