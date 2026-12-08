"""Predictions on new data with a saved model (Phase 5).

New data must look like the training data before the model sees it, so the
same cleaning steps are repeated here. ``apply_plan`` cannot be reused as it is:
it drops duplicate rows and constant columns, which is right for a training set
but wrong for a batch to score (a one-row file has only "constant" columns).

Text labels are mapped to the spelling seen in the training data ("yes " ->
"Yes"), so a new batch is cleaned consistently with what the model learned.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.training import predict_dataframe

MAX_PREDICT_ROWS = 10_000


def _canon(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().str.lower().str.replace(r"\s+", " ", regex=True)


def clean_for_prediction(
    df: pd.DataFrame, plan: dict[str, Any], reference: pd.DataFrame, features: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    """Clean ``df`` like the training data. Returns (feature frame, notes)."""
    out = df.copy()
    notes: list[str] = []

    # blanks -> missing, numbers stored as text -> numbers
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]):
            s = out[c].astype("string").str.strip()
            out[c] = s.mask((s == "").fillna(False))
    for c in plan.get("numeric_as_text", []):
        if c in out:
            before = int(out[c].isna().sum())
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
            bad = int(out[c].isna().sum()) - before
            if bad:
                notes.append(f"'{c}': {bad} values were not numbers and are treated as missing.")

    # dates stored as text -> the same year / month / weekday features
    for c in plan.get("datetime_as_text", []):
        if c in out:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(out[c], errors="coerce")
            out[f"{c}_year"] = parsed.dt.year.astype("float64")
            out[f"{c}_month"] = parsed.dt.month.astype("float64")
            out[f"{c}_weekday"] = parsed.dt.day_of_week.astype("float64")

    missing = [c for c in features if c not in out.columns]
    if missing:
        raise ValueError(f"Missing columns the model needs: {', '.join(missing)}")
    out = out[features].reset_index(drop=True)

    # match dtypes and label spellings to the training data
    for c in features:
        ref = reference[c]
        if pd.api.types.is_numeric_dtype(ref):
            before = int(out[c].isna().sum())
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
            bad = int(out[c].isna().sum()) - before
            if bad:
                notes.append(f"'{c}': {bad} values were not numbers and are treated as missing.")
        else:
            known = ref.dropna().astype(str)
            spelling = dict(zip(_canon(known), known))
            canon = _canon(out[c])
            mapped = canon.map(spelling)
            out[c] = mapped.where(mapped.notna(), out[c].astype("string")).astype(object)
            out[c] = out[c].where(out[c].notna(), np.nan)
            unseen = sorted(set(canon.dropna()) - set(spelling))
            if unseen:
                shown = ", ".join(unseen[:5]) + (" ..." if len(unseen) > 5 else "")
                notes.append(f"'{c}' has values not seen in training ({shown}).")
    return out, notes


def _live_metrics(task: str, classes: list[str], y_true: pd.Series, y_pred: list[Any]) -> dict:
    """Metrics on the new data, when it already contains the true answers."""
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score

    mask = y_true.notna().to_numpy()
    if mask.sum() < 2:
        return {}
    if task == "classification":
        truth = _canon(y_true[mask]).to_numpy()
        pred = _canon(pd.Series(np.asarray(y_pred, dtype=object)[mask])).to_numpy()
        average = "binary" if len(classes) == 2 else "macro"
        pos = _canon(pd.Series([classes[-1]]))[0] if len(classes) == 2 else 1
        return {
            "n_labelled": int(mask.sum()),
            "accuracy": round(float(accuracy_score(truth, pred)), 4),
            "f1": round(float(f1_score(truth, pred, average=average, pos_label=pos, zero_division=0)), 4),
        }
    truth = pd.to_numeric(y_true[mask], errors="coerce").to_numpy(dtype=float)
    pred = np.asarray(y_pred, dtype=float)[mask]
    ok = np.isfinite(truth)
    if ok.sum() < 2:
        return {}
    return {
        "n_labelled": int(ok.sum()),
        "mae": round(float(mean_absolute_error(truth[ok], pred[ok])), 4),
        "rmse": round(float(np.sqrt(np.mean((truth[ok] - pred[ok]) ** 2))), 4),
        "r2": round(float(r2_score(truth[ok], pred[ok])), 4),
    }


def predict_new_data(
    bundle: dict[str, Any], df: pd.DataFrame, plan: dict[str, Any], reference: pd.DataFrame
) -> dict[str, Any]:
    """Clean, predict and summarise. Returns a JSON-safe dict plus the clean frame."""
    if df.empty:
        raise ValueError("The file has no rows.")
    if len(df) > MAX_PREDICT_ROWS:
        raise ValueError(f"At most {MAX_PREDICT_ROWS:,} rows per request, got {len(df):,}.")
    report = bundle["report"]
    target, task = report["target"], report["task"]
    features = list(bundle["feature_names"])
    X, notes = clean_for_prediction(df, plan, reference, features)

    preds = predict_dataframe(bundle, X)
    rows: list[dict[str, Any]] = [{"row": i, "prediction": p} for i, p in enumerate(preds)]
    summary: dict[str, Any]
    if task == "classification":
        model = bundle["model"]
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)
            for r, p in zip(rows, proba):
                r["probability"] = round(float(p.max()), 4)
        counts = pd.Series(preds).value_counts()
        summary = {str(k): int(v) for k, v in counts.items()}
    else:
        values = np.asarray(preds, dtype=float)
        summary = {
            "mean": round(float(values.mean()), 4),
            "min": round(float(values.min()), 4),
            "max": round(float(values.max()), 4),
        }

    live: dict[str, Any] = {}
    if target in df:
        try:
            live = _live_metrics(task, bundle["classes"], df[target], preds)
        except ValueError as exc:  # e.g. labels the model has never seen
            notes.append(f"Could not score against '{target}' in the file: {exc}")
    return {
        "result": {
            "model": report["best_model"],
            "target": target,
            "task": task,
            "n_rows": int(len(X)),
            "summary": summary,
            "live_metrics": live,
            "notes": notes,
            "predictions": rows,
        },
        "features": X,
    }
