# AIDME: Autonomous AI Data & ML Engineer

Upload a dataset, describe a business problem, get a validated, deployable,
monitored ML model. Built as a multi-agent system (LangGraph) on top of
deterministic, tested Python pipelines.

**Status: Phase 5 (predictions and drift monitoring) complete.** Upload a
CSV/Excel file, get an automatic data profile, let a LangGraph pipeline clean
and validate it, cross-validate several models against a baseline, see which
columns drive the best model (SHAP), approve it, then use it on new data with
an automatic drift check.

## Design rule

Reliable Python does the data and ML work. LLM agents only plan, choose tools
and explain. Agents never execute arbitrary generated code.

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
- [ ] Phase 6: benchmark, auth, public deployment, demo video

## Project layout

```
frontend/     Streamlit UI
backend/      FastAPI app and services
ml_engine/    Deterministic data/ML code (profiling, preprocessing, validation)
agents/       Analyst and Quality agents
workflows/    LangGraph data-preparation pipeline
rag/          Retrieval (Phase 4)
monitoring/   Drift detection (PSI, KS test)
database/     SQLAlchemy models and connection
tests/        pytest suite
scripts/      Helper scripts
docker/       Dockerfile
```
