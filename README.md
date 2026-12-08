# AIDME: Autonomous AI Data & ML Engineer

[![tests](https://github.com/manideepgalipellids/AIDME-autonomous-ML-engineer-project/actions/workflows/tests.yml/badge.svg)](https://github.com/manideepgalipellids/AIDME-autonomous-ML-engineer-project/actions/workflows/tests.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![Live demo](https://img.shields.io/badge/live%20demo-open%20the%20app-FF4B4B?logo=streamlit&logoColor=white)](https://aidme-autonomous-ml-engineer-project-mqxiocr6zxuypfd6ovqbvs.streamlit.app)

**Upload a messy CSV and get back a cleaned dataset, a validated model, an
explanation of what drives it, and a monitored prediction service.** A
LangGraph multi-agent workflow plans the work; deterministic, tested Python
does it.

**[Try the live demo](https://aidme-autonomous-ml-engineer-project-mqxiocr6zxuypfd6ovqbvs.streamlit.app)**: click *Try it with sample data* and go from a
messy CSV to an approved, explained model with drift monitoring in about a
minute. (If the app was asleep, it wakes up in under a minute.)

![Model explanation in the AIDME app](docs/images/explanation.png)

## What it does

```mermaid
flowchart LR
    A[Upload CSV / Excel] --> B[Profile<br/>quality issues, likely target]
    B --> C[LangGraph pipeline<br/>Analyst > Quality > Preprocess > Validate<br/>with repair-and-retry]
    C --> D[Train<br/>cross-validated models<br/>vs. a baseline, MLflow]
    D --> E[Explain<br/>SHAP per column]
    E --> F{Human review}
    F -- approved --> G[Predict on new data<br/>+ drift check]
    F -- rejected --> D
```

| Step | Result on the included messy churn sample (1,030 rows) |
| --- | --- |
| Profile | Finds 30 duplicate rows, a constant column, about 6% missing charges, `Yes` / `yes ` / `YES` labels, numbers stored as text |
| Prepare | Fixes all of them automatically: 1,000 clean rows, 6 columns, validation passed |
| Train | Logistic regression wins (F1 0.43 vs. 0.00 for the baseline that always predicts "no churn") |
| Explain | Tenure (39%), total charges (29%) and contract type (28%) drive churn; longer tenure lowers it |
| Predict | On 200 new customers: live F1 0.42, matching the cross-validated estimate |
| Monitor | Normal new customers: all columns stable. A shifted batch: significant drift on 4 of 5 columns, plus an unseen contract type |

<details>
<summary>More screenshots</summary>

**Automatic data profile**

![Data profile](docs/images/profile.png)

**Data preparation by the agent pipeline**

![Data preparation](docs/images/prepare.png)

**Cross-validated model comparison against a baseline**

![Model training](docs/images/training.png)

**Predictions with live accuracy (approved models only)**

![Predictions](docs/images/predictions.png)

</details>

## Engineering decisions

- **Agents plan, code acts.** Agents decide *what* to do (which target, which
  repair from a fixed table, whether to retry); tested Python does it. An
  optional LLM may pick the target among existing columns and write the
  summary, but never runs generated code. Without an API key everything works
  with rule-based fallbacks.
- **No data leakage.** Imputation, scaling and encoding sit inside the sklearn
  Pipeline, so every cross-validation fold learns them from its own training part.
- **Honest metrics.** Models are ranked by F1 (not accuracy, which the
  "always no" baseline already gets to 65%), and a model that cannot beat the
  baseline is flagged.
- **Humans stay in control.** Every model starts as *pending*; only approved
  models can make predictions, and approving one that does not beat the
  baseline requires a written reason.
- **Explanations people can read.** SHAP values are summed back to the original
  columns, so `contract` is one bar, not one per one-hot category.
- **Drift that does not cry wolf.** PSI per column, with missing values judged
  separately, because PSI over-reacts when training data had missing values and
  new data has none.
- **Privacy.** With an LLM key set, only aggregate statistics leave the machine;
  uploads can be deleted with all derived files (GDPR).
- **Tested.** 75+ pytest tests across profiling, cleaning, the agent graph
  (including a LangGraph-vs-plain-Python parity check), training, explanations,
  drift and the API, run on every push by GitHub Actions.

## Tech stack

Python 3.11 · LangGraph · scikit-learn · XGBoost · SHAP · MLflow · FastAPI ·
SQLAlchemy (SQLite or PostgreSQL) · Streamlit · Docker Compose · pytest ·
GitHub Actions

## Quick start (no Docker)

```bash
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # optional: add OPENAI_API_KEY

# terminal 1: API  (SQLite file, no database setup needed)
uvicorn backend.main:app --reload

# terminal 2: UI
streamlit run frontend/app.py
```

Open http://localhost:8501 and upload `datasets/sample/synthetic_dirty_churn.csv`.
API docs: http://localhost:8000/docs

## Quick start (Docker Compose, PostgreSQL)

```bash
cp .env.example .env                 # set POSTGRES_PASSWORD
docker compose up --build
```

UI on http://localhost:8501, API on http://localhost:8000.

## Public demo (Streamlit Community Cloud)

The demo runs as a single Streamlit app: with `EMBEDDED_API=1` the UI starts the
FastAPI backend inside its own process, so one free app hosts everything.
`DEMO_MODE=1` adds a **Try it with sample data** button, one-click sample
batches for predictions, a 10 MB upload limit, and each visitor only sees their
own datasets. MLflow tracking is switched off there to save memory, and data is
wiped when the app restarts.

Deploy: on https://share.streamlit.io choose this repository, branch `main`,
main file `frontend/app.py`, Python 3.11, and in *Advanced settings > Secrets* add

```toml
DEMO_MODE = "1"
EMBEDDED_API = "1"
```

The root `Dockerfile` builds the same single-container demo for any Docker host:
`docker build -t aidme-demo . && docker run -p 7860:7860 aidme-demo`.

## Data preparation pipeline (Phase 2)

```
START -> analyst -> quality -> preprocess -> validate -> END
                      ^                          |
                      +------ retry (repair) ----+
```

| Step | What it does |
| --- | --- |
| Analyst | Picks the target column and task. Your choice wins; otherwise an optional LLM may choose among existing columns; otherwise a heuristic. The task type is always derived deterministically. |
| Quality | Builds a cleaning plan from the profile. On a recoverable validation error it applies a repair from an explicit table (`agents/data_quality.py`) and retries. |
| Preprocess | Fixes numbers stored as text, unifies labels (`Yes` / `yes `), splits date text into features, removes duplicate rows, rows without a target, identifier, constant and empty columns. |
| Validate | Checks target, class counts, row count, infinite values, and fits the real sklearn preprocessor as a smoke test. Unrecoverable errors stop the run with a clear reason. |

Design notes:

- **Cleaning vs. learning.** `apply_plan` learns nothing from the data, so it
  is safe before splitting. `build_preprocessor` (impute, scale, one-hot)
  learns statistics, so Phase 3 must fit it on training folds only, inside a
  Pipeline. Phase 2 only uses it as a smoke test.
- **Missing values are kept as signal.** Numeric columns get a
  missing-indicator; categorical columns get an explicit `__missing__`
  category. A column that is missing because "this option has no such feature"
  is information, not noise.
- **Failures are results, not crashes.** The API returns HTTP 200 with
  `status: "failed"` and the reasons.
- `engine="python"` runs the same nodes without LangGraph (used for fast unit
  tests); `PIPELINE_ENGINE` selects the engine for the API.

API: `POST /datasets/{id}/prepare`, `GET /datasets/{id}/prepared`,
`GET /prepared/{run_id}`, `GET /prepared/{run_id}/download`.

## Model training (Phase 3)

`POST /prepared/{run_id}/train` cross-validates Logistic Regression / Ridge,
Random Forest and XGBoost (if installed) against a trivial baseline.

- The preprocessor is inside the sklearn Pipeline, so every CV fold fits it on
  its own training part only (no leakage).
- Classification is ranked by F1 (macro for multiclass), regression by RMSE.
  Accuracy, precision, recall, ROC-AUC, MAE and R2 are reported too.
- A model that cannot beat the baseline is flagged instead of presented as a success.
- Metrics are cross-validated estimates, not a separate test set.
- The best model is refitted on all rows and saved as `.joblib`.
- If MLflow is installed, each run is logged (parent run + one child per model):
  `mlflow ui --backend-store-uri sqlite:///mlflow.db`

## Explanations and human review (Phase 4)

`POST /training/{id}/explain` explains the trained model; the result is cached
(`GET /training/{id}/explanation`, or `"refresh": true` to recompute).

- **SHAP** for tree models (TreeExplainer) and linear models (LinearExplainer).
  Values are computed on the model's preprocessed features and **summed back to
  the original columns**, so a one-hot column such as `contract` is one bar, not
  three. For numeric columns the report says whether higher values push the
  prediction up or down.
- **Permutation importance** is the fallback when SHAP is not installed or does
  not support the model: how much the score drops when a column is shuffled.
- Explanations use (a sample of) the prepared training data, so they describe
  what the model learned, not how well it generalises.

`POST /training/{id}/review` with `{"decision": "approved" | "rejected", "note": ...}`
records a human decision. Every trained model starts as **pending**. Approving a
model that does not beat the baseline requires a written note, so that choice is
deliberate and on record. The UI shows the explanation chart next to the
Approve / Reject buttons, so the reviewer sees *why* before deciding.

## Predictions and drift monitoring (Phase 5)

`POST /training/{id}/predict` (file upload) scores new rows. Only an
**approved** model can be used; otherwise the API answers 409.

- New data is cleaned like the training data: numbers stored as text, blanks,
  date columns, and label spellings mapped to the training data's spelling
  (`"basic "` -> `"Basic"`). Values never seen in training are reported.
- If the file also has the target column, the response includes **live
  metrics** on those rows (accuracy / F1, or MAE / RMSE / R2).
- Every prediction request includes a **drift report**. `POST /training/{id}/drift`
  runs the drift check alone (no approval needed).

Drift (`monitoring/drift.py`) compares each feature with the training data
using the **Population Stability Index** (numeric columns bucketed by training
deciles, categories by value, unseen categories in their own bucket), plus a
Kolmogorov-Smirnov p-value for numeric columns. PSI < 0.1 is stable, 0.1 to
0.25 moderate, > 0.25 significant. Missing values are judged separately, by how
much the missing rate changes (10 / 20 percentage points), because PSI
over-reacts to buckets that are empty on one side.

Try it: `python scripts/make_new_batches.py` writes two files to
`datasets/sample/`: `new_customers.csv` (same kind of customers, expect
"stable") and `new_customers_drifted.csv` (newer, short-tenure customers with a
contract type the model has never seen, expect "significant").

## Tests

```bash
pytest
```

`test_ml.py` covers profiling, `test_preprocessing.py` cleaning and validation,
`test_pipeline.py` the agents and workflow (including retry and failure paths,
and a LangGraph-vs-Python parity check), `test_training.py` model comparison,
`test_explain.py` SHAP and permutation explanations (checking they find the one
column that really drives the target), `test_serving.py` cleaning and scoring
new data, `test_drift.py` drift detection, `test_api.py` the HTTP endpoints. The
API and LangGraph tests skip themselves if those packages are not installed.

## Sample data

- `python scripts/make_synthetic_data.py` creates a deliberately messy churn
  dataset (missing values, duplicates, numbers stored as text, outliers, a
  constant column, inconsistent labels).
- Download the real Telco churn dataset from Kaggle
  (https://www.kaggle.com/datasets/blastchar/telco-customer-churn) into
  `datasets/sample/`. Its `TotalCharges` column is text with blank entries,
  which the profiler detects.

## Privacy (GDPR)

- When an OpenAI key is set, only aggregate statistics are sent to the LLM.
  Raw cell values (samples, top values, label variants) are stripped first.
  Column names are still sent.
- Uploaded files are stored on disk under random IDs. `DELETE /datasets/{id}`
  removes the file and its metadata.
- Before real users: add authentication, a retention policy, and a data
  processing agreement with your LLM provider.

## Roadmap

- [x] Phase 1: upload, profiling, summary, API, UI, Docker
- [x] Phase 2: LangGraph graph (Analyst, Quality, Preprocess, Validate) with retry
- [x] Phase 3: cross-validated model comparison, baseline check, MLflow logging
- [x] Phase 4: SHAP / permutation explanations, human approval
- [ ] Phase 4b: RAG over past runs, agent memory
- [x] Phase 5: prediction endpoint for approved models, PSI / KS drift monitoring
- [x] Phase 6: README with screenshots, CI with GitHub Actions
- [x] Public demo on Streamlit Community Cloud (embedded API, demo mode)
- [ ] Next: benchmark on public datasets, authentication

## Project layout

```
frontend/     Streamlit UI
backend/      FastAPI app and services
ml_engine/    Deterministic data/ML code (profiling, preprocessing, validation)
agents/       Analyst and Quality agents
workflows/    LangGraph data-preparation pipeline
rag/          Retrieval (planned)
monitoring/   Drift detection (PSI, KS test)
database/     SQLAlchemy models and connection
tests/        pytest suite
scripts/      Helper scripts
docker/       Dockerfile
```
