"""AIDME Streamlit frontend: upload, profile, prepare, train, explain and review."""

import os
import sys
import threading
import time
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]


def _setting(name: str, default: str = "") -> str:
    """Environment variable, else a Streamlit secret (used on Streamlit Community Cloud)."""
    if os.getenv(name):
        return os.environ[name]
    try:
        return str(st.secrets.get(name, default))
    except Exception:  # noqa: BLE001 - no secrets file locally
        return default


def _truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes"}


DEMO_MODE = _truthy(_setting("DEMO_MODE"))
EMBEDDED_API = _truthy(_setting("EMBEDDED_API"))
API_URL = ("http://127.0.0.1:8000" if EMBEDDED_API
           else _setting("API_URL", "http://localhost:8000")).rstrip("/")
SAMPLES = ROOT / "datasets" / "sample"
REPO_URL = "https://github.com/manideepgalipellids/AIDME-autonomous-ML-engineer-project"

st.set_page_config(page_title="AIDME", page_icon="🧠", layout="wide")


@st.cache_resource(show_spinner="Starting the AIDME engine (first visit takes a few seconds)...")
def start_embedded_api() -> bool:
    """Run the FastAPI backend inside this process (for single-app hosts such as
    Streamlit Community Cloud). Started once per server process."""
    data_dir = Path(os.getenv("DATA_DIR", "/tmp/aidme-data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("DATA_DIR", str(data_dir))
    os.environ.setdefault("DATABASE_URL", f"sqlite:///{data_dir}/aidme.db")
    os.environ.setdefault("MAX_UPLOAD_MB", "10")
    os.environ.setdefault("MLFLOW_DISABLED", "1")  # saves memory on small free hosts
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import uvicorn

    from backend.main import app as api_app

    server = uvicorn.Server(uvicorn.Config(api_app, host="127.0.0.1", port=8000, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(60):
        try:
            if requests.get("http://127.0.0.1:8000/health", timeout=1).ok:
                return True
        except requests.RequestException:
            time.sleep(0.5)
    return False


if EMBEDDED_API and not start_embedded_api():
    st.error("The AIDME engine did not start. Please reload the page in a minute.")
    st.stop()
st.title("AIDME: Autonomous AI Data & ML Engineer")
st.caption("Upload a messy dataset; AIDME cleans it, trains and explains a model, "
           "and serves predictions once you approve it.")
if DEMO_MODE:
    st.info(
        "**Public demo.** Click **Try it with sample data** to walk through the whole flow "
        "in about a minute. Please do not upload personal or confidential data; "
        f"everything is deleted when the demo restarts. [Source code on GitHub]({REPO_URL})"
    )


def api(method: str, path: str, **kwargs):
    return requests.request(method, f"{API_URL}{path}", timeout=120, **kwargs)


def show_dataset(ds: dict) -> None:
    profile = ds["profile"]
    o = profile["overview"]

    st.subheader(ds["filename"])
    source = "AI-written" if ds["summary_source"] == "llm" else "rule-based"
    st.info(f"**Summary ({source})**\n\n{ds['summary']}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{o['n_rows']:,}")
    c2.metric("Columns", o["n_cols"])
    c3.metric("Missing cells", f"{o['missing_cell_pct']}%")
    c4.metric("Duplicate rows", o["duplicate_rows"])

    st.markdown("#### Data-quality issues")
    if profile["issues"]:
        st.dataframe(pd.DataFrame(profile["issues"]), hide_index=True)
    else:
        st.success("No issues detected.")

    st.markdown("#### Likely prediction targets")
    if profile["candidate_targets"]:
        st.dataframe(pd.DataFrame(profile["candidate_targets"]), hide_index=True)
    else:
        st.write("No obvious target column found.")

    st.markdown("#### Columns")
    rows = []
    for col in profile["columns"]:
        num = col.get("numeric") or {}
        rows.append(
            {
                "column": col["name"],
                "type": col["inferred_type"],
                "dtype": col["dtype"],
                "missing %": col["missing_pct"],
                "unique": col["n_unique"],
                "mean": num.get("mean"),
                "min": num.get("min"),
                "max": num.get("max"),
                "outlier %": num.get("outlier_pct"),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def show_run(run: dict) -> None:
    report = run["report"]
    if run["status"] == "succeeded":
        st.success("Data preparation succeeded.")
    else:
        st.error("Data preparation failed.")
        for message in report["errors"]:
            st.write(f"- {message}")

    analyst = report.get("analyst")
    if analyst:
        st.write(
            f"**Target:** `{analyst['target']}` ({analyst['task']}), chosen by "
            f"{analyst['source']}. {analyst['reason']}"
        )

    if report.get("rows_after") is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", f"{report['rows_after']:,}", f"{report['rows_after'] - report['rows_before']:,}")
        c2.metric(
            "Columns", report["cols_after"], report["cols_after"] - report["cols_before"]
        )
        c3.metric("Repair retries", report["attempts"])

    if report["changes"]:
        st.markdown("**What was changed**")
        for change in report["changes"]:
            st.write(f"- {change}")

    validation = report.get("validation") or {}
    for warning in validation.get("warnings", []):
        st.warning(warning["message"])

    with st.expander("Pipeline log"):
        for line in report["log"]:
            st.write(f"- {line}")

    if run["has_output"]:
        resp = api("GET", f"/prepared/{run['id']}/download")
        if resp.status_code == 200:
            st.download_button(
                "Download prepared CSV",
                data=resp.content,
                file_name=f"prepared_{run['id'][:8]}.csv",
                mime="text/csv",
                key=f"dl_{run['id']}",
            )


def show_training(tr: dict) -> None:
    report = tr["report"]
    if tr["status"] != "succeeded":
        st.error(f"Training failed: {report.get('error', 'unknown error')}")
        return
    primary = report["primary_metric"]
    st.success(
        f"Best model: **{report['best_model']}** "
        f"({primary} = {next(r for r in report['results'] if r['model'] == report['best_model'])['metrics'][primary]})"
    )
    if report["beats_baseline"] is False:
        st.warning("The best model does not beat the trivial baseline.")
    for note in report["notes"]:
        st.info(note)
    rows = []
    for r in report["results"]:
        if r["status"] == "ok":
            rows.append({"rank": str(r.get("rank", "-")), "model": r["model"],
                         **{k: v for k, v in r["metrics"].items() if not k.endswith("_std")}})
        else:
            rows.append({"rank": "-", "model": r["model"], "error": r["error"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(f"{report['cv_folds']}-fold cross-validation. {report['note_on_metrics']}")
    if tr["has_model"]:
        resp = api("GET", f"/training/{tr['id']}/model")
        if resp.status_code == 200:
            st.download_button("Download trained model (.joblib)", resp.content,
                               file_name=f"model_{tr['id'][:8]}.joblib", key=f"mdl_{tr['id']}")
    if tr.get("mlflow_run_id"):
        st.caption(f"Logged to MLflow (run {tr['mlflow_run_id'][:8]}). Open it with: mlflow ui --backend-store-uri sqlite:///mlflow.db")
    if tr["has_model"]:
        explanation_section(tr)
        review_section(tr)
        predict_section(tr)


def show_explanation(ex: dict) -> None:
    report = ex["report"]
    rows = pd.DataFrame(report["features"])
    if "direction" in rows:  # categories have no up/down direction
        rows["direction"] = rows["direction"].fillna("n/a (category)")
    if rows.empty:
        st.write("No features to explain.")
        return
    title = "SHAP" if report["method"] == "shap" else "Permutation importance"
    st.caption(
        f"{title} for **{report['model']}** ({report['explainer']}), "
        f"on {report['n_rows_explained']:,} rows of the prepared data."
    )
    chart = (
        alt.Chart(rows)
        .mark_bar()
        .encode(
            x=alt.X("share_pct:Q", title="Share of importance (%)"),
            y=alt.Y("feature:N", sort="-x", title=None,
                    axis=alt.Axis(labelOverlap=False, labelLimit=260)),
            tooltip=["feature", "share_pct", "importance", "direction"],
        )
        .properties(height=max(140, 40 * len(rows)))
    )
    st.altair_chart(chart)
    st.dataframe(rows, hide_index=True)
    for note in report["notes"]:
        st.caption(note)


def explanation_section(tr: dict) -> None:
    st.markdown("#### Why does the model predict this?")
    key = f"expl_{tr['id']}"
    if key not in st.session_state:  # show a cached explanation if one exists
        resp = api("GET", f"/training/{tr['id']}/explanation")
        st.session_state[key] = resp.json() if resp.status_code == 200 else None
    if st.session_state[key] is None:
        if st.button("Explain model", key=f"explbtn_{tr['id']}"):
            with st.spinner("Computing explanations..."):
                try:
                    resp = api("POST", f"/training/{tr['id']}/explain", json={})
                except requests.RequestException as exc:
                    st.error(f"Request failed: {exc}")
                else:
                    if resp.status_code == 200:
                        st.session_state[key] = resp.json()
                        st.rerun()
                    else:
                        st.error(resp.json().get("detail", resp.text))
    else:
        show_explanation(st.session_state[key])


def review_section(tr: dict) -> None:
    st.markdown("#### Human review")
    review = tr.get("review") or {"decision": "pending"}
    decision = review["decision"]
    if decision == "approved":
        st.success(f"Approved{': ' + review['note'] if review.get('note') else ''}")
    elif decision == "rejected":
        st.error(f"Rejected{': ' + review['note'] if review.get('note') else ''}")
    else:
        st.info("Pending: this model is not final until a person approves it.")
    if tr["report"].get("beats_baseline") is False:
        st.caption("This model does not beat the baseline, so approving it needs a note.")
    note = st.text_input("Note (optional)", key=f"note_{tr['id']}",
                         placeholder="e.g. Checked the explanations; tenure and contract make sense.")
    c1, c2 = st.columns(2)
    choice = None
    if c1.button("Approve model", type="primary", key=f"approvebtn_{tr['id']}"):
        choice = "approved"
    if c2.button("Reject model", key=f"rejectbtn_{tr['id']}"):
        choice = "rejected"
    if choice:
        resp = api("POST", f"/training/{tr['id']}/review", json={"decision": choice, "note": note})
        if resp.status_code == 200:
            st.session_state[f"train_{tr['prepared_run_id']}"] = resp.json()
            st.rerun()
        else:
            st.error(resp.json().get("detail", resp.text))


DRIFT_ICON = {"stable": "🟢", "moderate": "🟡", "significant": "🔴"}


def show_drift(drift: dict) -> None:
    status = drift["status"]
    text = {
        "stable": "New data looks like the training data.",
        "moderate": "Some columns have shifted a little.",
        "significant": "New data differs clearly from the training data.",
    }[status]
    st.markdown(f"**Drift check:** {DRIFT_ICON[status]} {text}")
    rows = [
        {
            "": DRIFT_ICON[c["status"]],
            "column": c["column"],
            "PSI": c["psi"],
            "status": c["status"],
            "mean (train)": c.get("mean_reference"),
            "mean (new)": c.get("mean_current"),
            "missing % (train)": c["missing_reference_pct"],
            "missing % (new)": c["missing_current_pct"],
            "new categories": ", ".join(c.get("new_categories", [])),
        }
        for c in drift["columns"]
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    for note in drift["notes"]:
        st.warning(note)
    st.caption("PSI below 0.1 is stable, 0.1 to 0.25 a moderate shift, above 0.25 a significant shift.")


def predict_section(tr: dict) -> None:
    st.markdown("#### Use the model on new data")
    if (tr.get("review") or {}).get("decision") != "approved":
        st.caption("Approve the model above to use it for predictions.")
        return
    st.caption("Upload new rows with the same columns. The target column is optional: "
               "if it is there, you also get live accuracy on those rows.")
    key = f"pred_{tr['id']}"

    def run(name: str, content: bytes) -> None:
        with st.spinner("Scoring..."):
            try:
                resp = api("POST", f"/training/{tr['id']}/predict", files={"file": (name, content)})
            except requests.RequestException as exc:
                st.error(f"Request failed: {exc}")
                return
        if resp.status_code == 200:
            st.session_state[key] = resp.json()
            st.session_state[f"{key}_file"] = name
        else:
            st.session_state.pop(key, None)
            st.error(resp.json().get("detail", resp.text))

    samples = [("new_customers.csv", "Sample: similar new customers"),
               ("new_customers_drifted.csv", "Sample: changed customer base (drift)")]
    available = [(f, label) for f, label in samples if (SAMPLES / f).exists()]
    if available:
        cols = st.columns(len(available))
        for col, (fname, label) in zip(cols, available):
            if col.button(label, key=f"sample_{fname}_{tr['id']}"):
                run(fname, (SAMPLES / fname).read_bytes())
    upload = st.file_uploader("Or upload your own file (CSV or Excel)",
                              type=["csv", "tsv", "txt", "xlsx"], key=f"newdata_{tr['id']}")
    if upload is not None and st.button("Predict", type="primary", key=f"predbtn_{tr['id']}"):
        run(upload.name, upload.getvalue())
    result = st.session_state.get(key)
    if not result:
        return
    st.success(f"Scored {result['n_rows']:,} rows from `{st.session_state.get(key + '_file', 'your file')}` "
               f"with **{result['model']}**.")
    summary = result["summary"]
    cols = st.columns(max(1, len(summary)))
    for col, (label, value) in zip(cols, summary.items()):
        col.metric(f"{result['target']} = {label}" if result["task"] == "classification" else label,
                   f"{value:,}" if isinstance(value, int) else value)
    live = result.get("live_metrics") or {}
    if live:
        shown = ", ".join(f"{k} {v}" for k, v in live.items() if k != "n_labelled")
        st.info(f"Live check on {live['n_labelled']:,} labelled rows: {shown}")
    for note in result["notes"]:
        st.warning(note)
    preds = pd.DataFrame(result["predictions"])
    st.dataframe(preds.head(200), hide_index=True)
    st.download_button("Download predictions (CSV)", preds.to_csv(index=False).encode(),
                       file_name=f"predictions_{tr['id'][:8]}.csv", key=f"preddl_{tr['id']}")
    show_drift(result["drift"])


def training_section(run: dict) -> None:
    if run["status"] != "succeeded":
        return
    st.divider()
    st.subheader("Train and compare models")
    folds = st.slider("Cross-validation folds", 2, 10, 5, key=f"folds_{run['id']}")
    if st.button("Train models", type="primary", key=f"trainbtn_{run['id']}"):
        with st.spinner("Training (this can take a minute)..."):
            try:
                resp = api("POST", f"/prepared/{run['id']}/train", json={"cv_folds": folds})
            except requests.RequestException as exc:
                st.error(f"Request failed: {exc}")
            else:
                if resp.status_code == 200:
                    st.session_state[f"train_{run['id']}"] = resp.json()
                else:
                    st.error(resp.json().get("detail", resp.text))
    tr = st.session_state.get(f"train_{run['id']}")
    if tr:
        show_training(tr)


def prepare_section(ds: dict) -> None:
    st.divider()
    st.subheader("Prepare data for machine learning")
    st.caption(
        "Runs the Analyst, Quality, Preprocess and Validate steps. "
        "Leave the target on auto-detect or choose the column you want to predict."
    )
    columns = [c["name"] for c in ds["profile"]["columns"]]
    c1, c2 = st.columns(2)
    target = c1.selectbox("Target column", ["(auto-detect)", *columns], key=f"target_{ds['id']}")
    task = c2.selectbox(
        "Task", ["auto", "classification", "regression"], key=f"task_{ds['id']}"
    )
    instruction = st.text_input(
        "Instruction (optional)",
        placeholder="e.g. Predict which customers will churn",
        key=f"instr_{ds['id']}",
    )
    if st.button("Run preparation", type="primary", key=f"prep_{ds['id']}"):
        body = {
            "target": None if target == "(auto-detect)" else target,
            "task": None if task == "auto" else task,
            "instruction": instruction or None,
        }
        with st.spinner("Preparing data..."):
            try:
                resp = api("POST", f"/datasets/{ds['id']}/prepare", json=body)
            except requests.RequestException as exc:
                st.error(f"Request failed: {exc}")
            else:
                if resp.status_code == 200:
                    st.session_state[f"run_{ds['id']}"] = resp.json()
                else:
                    st.error(resp.json().get("detail", resp.text))

    run = st.session_state.get(f"run_{ds['id']}")
    if run:
        show_run(run)
        training_section(run)


with st.sidebar:
    st.header("Datasets")
    try:
        history = api("GET", "/datasets").json()
    except requests.RequestException:
        history = []
        st.error(f"Cannot reach the API at {API_URL}. Is the backend running?")
    if DEMO_MODE:  # visitors only see their own uploads
        mine = st.session_state.get("mine", [])
        history = [h for h in history if h["id"] in mine]
        if not history:
            st.caption("Your datasets will appear here.")
    for item in history:
        if st.button(f"{item['filename']} ({item['n_rows']:,} rows)", key=item["id"]):
            st.session_state["selected"] = item["id"]

def analyze(name: str, content: bytes) -> None:
    with st.spinner("Profiling dataset..."):
        try:
            resp = api("POST", "/datasets", files={"file": (name, content)})
        except requests.RequestException as exc:
            st.error(f"Request failed: {exc}")
            return
    if resp.status_code == 201:
        st.session_state["selected"] = resp.json()["id"]
        st.session_state["fresh"] = resp.json()
        st.session_state.setdefault("mine", []).append(resp.json()["id"])
        st.rerun()  # refresh the sidebar list
    else:
        st.error(resp.json().get("detail", resp.text))


SAMPLE_TRAIN = SAMPLES / "synthetic_dirty_churn.csv"
if SAMPLE_TRAIN.exists() and st.button(
    "Try it with sample data", help="A deliberately messy customer-churn dataset (1,030 rows)."
):
    analyze(SAMPLE_TRAIN.name, SAMPLE_TRAIN.read_bytes())
uploaded = st.file_uploader("Or upload your own CSV or Excel file", type=["csv", "tsv", "txt", "xlsx"])
if uploaded and st.button("Analyze dataset", type="primary"):
    analyze(uploaded.name, uploaded.getvalue())

selected = st.session_state.get("selected")
if selected:
    fresh = st.session_state.get("fresh")
    if fresh and fresh["id"] == selected:
        dataset = fresh
    else:
        r = api("GET", f"/datasets/{selected}")
        dataset = r.json() if r.status_code == 200 else None
    if dataset:
        show_dataset(dataset)
        prepare_section(dataset)
        st.divider()
        if st.button("Delete this dataset"):
            api("DELETE", f"/datasets/{selected}")
            st.session_state.pop("selected", None)
            st.session_state.pop("fresh", None)
            st.rerun()
    else:
        st.warning("That dataset no longer exists.")
        st.session_state.pop("selected", None)
