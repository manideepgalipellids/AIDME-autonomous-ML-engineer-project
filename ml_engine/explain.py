"""Model explanations (Phase 4): which input columns drive the predictions.

Two methods, chosen automatically:

- ``shap``: SHAP values for the fitted model. Tree models (random forest,
  XGBoost) use TreeExplainer, linear models use LinearExplainer. The values are
  computed on the model's own (preprocessed) features and then summed back to
  the original columns, so a one-hot encoded column such as ``plan`` appears
  once, not as ``plan_basic`` / ``plan_pro`` / ...
- ``permutation``: sklearn permutation importance on the whole pipeline (how
  much the primary metric drops when one column is shuffled). Used when SHAP
  is not installed, does not support the model, or fails.

Explanations are computed on the prepared training data (a sample of it), so
they describe what the model learned, not how well it generalises.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

logger = logging.getLogger("aidme.explain")

MAX_ROWS = 500
TOP_N = 30


def _matching_column(name: str, columns: list[str]) -> str:
    """Original column that produced the transformed feature ``name``."""
    hits = [
        c for c in columns
        if name == c or name == f"missingindicator_{c}" or name.startswith(f"{c}_")
    ]
    return max(hits, key=len) if hits else name


def source_columns(prep) -> list[str]:
    """For each output column of a fitted ColumnTransformer, its original column."""
    out: list[str] = []
    for name, transformer, cols in prep.transformers_:
        if name == "remainder" or transformer == "drop" or len(cols) == 0:
            continue
        cols = [str(c) for c in cols]
        for feature in transformer.get_feature_names_out(cols):
            out.append(_matching_column(str(feature), cols))
    return out


def _encode_target(df: pd.DataFrame, target: str, classes: list[str]) -> np.ndarray:
    if classes:
        index = {c: i for i, c in enumerate(classes)}
        y = df[target].astype(str).map(index)
        if y.isna().any():
            raise ValueError("The data contains target values the model has not seen.")
        return y.to_numpy(dtype=int)
    return pd.to_numeric(df[target], errors="raise").to_numpy(dtype=float)


def _shap_by_column(pipe, X: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """SHAP values summed per original column: (rows x columns frame, explainer name)."""
    import shap  # optional dependency

    prep, est = pipe.named_steps["prep"], pipe.named_steps["model"]
    Xt = np.asarray(prep.transform(X), dtype=float)
    kind = type(est).__name__
    if hasattr(est, "estimators_") or kind.startswith("XGB"):
        values = shap.TreeExplainer(est).shap_values(Xt, check_additivity=False)
        explainer = "TreeExplainer"
    elif hasattr(est, "coef_"):
        values = shap.LinearExplainer(est, Xt).shap_values(Xt)
        explainer = "LinearExplainer"
    else:
        raise ValueError(f"SHAP is not set up for {kind}.")

    if isinstance(values, list):  # older shap: one array per class
        values = np.stack(values, axis=-1)
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 3:
        # binary: explain the positive class; multiclass: average magnitude over classes
        arr = arr[..., 1] if arr.shape[-1] == 2 else np.abs(arr).mean(axis=-1)
    if arr.shape != Xt.shape:
        raise ValueError(f"Unexpected SHAP output shape {arr.shape}.")

    sources = source_columns(prep)
    if len(sources) != arr.shape[1]:
        raise ValueError("Could not map SHAP values back to the input columns.")
    per_feature = pd.DataFrame(arr, columns=range(arr.shape[1]))
    grouped = per_feature.T.groupby(sources, sort=False).sum().T  # rows x original columns
    return grouped, explainer


def _direction(raw: pd.Series, contribution: pd.Series) -> str | None:
    """For numeric columns: do higher values push the prediction up or down?"""
    if not pd.api.types.is_numeric_dtype(raw):
        return None
    x = raw.fillna(raw.median())
    if x.nunique() < 2 or contribution.nunique() < 2:
        return None
    corr = float(np.corrcoef(x.to_numpy(dtype=float), contribution.to_numpy(dtype=float))[0, 1])
    if not np.isfinite(corr) or abs(corr) < 0.1:
        return "mixed"
    return "higher increases" if corr > 0 else "higher decreases"


def _rows(importance: pd.Series, directions: dict[str, str | None]) -> list[dict[str, Any]]:
    importance = importance.sort_values(ascending=False).head(TOP_N)
    positive = importance.clip(lower=0)
    total = float(positive.sum())
    return [
        {
            "feature": str(col),
            "importance": round(float(val), 6),
            "share_pct": round(100 * float(positive[col]) / total, 1) if total > 0 else 0.0,
            "direction": directions.get(col),
        }
        for col, val in importance.items()
    ]


def explain_model(
    bundle: dict[str, Any],
    df: pd.DataFrame,
    *,
    method: str = "auto",
    max_rows: int = MAX_ROWS,
    seed: int = 42,
) -> dict[str, Any]:
    """Global explanation of a saved model bundle on (a sample of) its data.

    ``method``: "auto" (SHAP if possible, otherwise permutation), "shap" or
    "permutation". Returns a JSON-safe report. Raises ValueError on bad input.
    """
    if method not in {"auto", "shap", "permutation"}:
        raise ValueError(f"Unknown method '{method}'.")
    report = bundle["report"]
    target, task = report["target"], report["task"]
    features: list[str] = list(bundle["feature_names"])
    missing = [c for c in [*features, target] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")

    data = df[[*features, target]].dropna(subset=[target])
    if len(data) > max_rows:
        data = data.sample(n=max_rows, random_state=seed)
    if len(data) < 10:
        raise ValueError("Need at least 10 rows to explain the model.")
    X = data[features]
    pipe = bundle["model"]
    notes: list[str] = []

    if method in {"auto", "shap"}:
        try:
            grouped, explainer = _shap_by_column(pipe, X)
            importance = grouped.abs().mean(axis=0)
            directions = {c: _direction(X[c], grouped[c]) for c in grouped.columns}
            if task == "classification" and len(bundle["classes"]) == 2:
                notes.append(
                    f"Direction refers to the probability of '{bundle['classes'][1]}'."
                )
            elif task == "classification":
                notes.append("Multiclass model: importance is averaged over classes.")
                directions = {c: None for c in directions}
            return {
                "method": "shap",
                "explainer": explainer,
                "model": report["best_model"],
                "target": target,
                "n_rows_explained": int(len(X)),
                "features": _rows(importance, directions),
                "notes": notes + [
                    "Importance is the mean absolute SHAP value per column, "
                    "in the model's output units; compare columns via share_pct."
                ],
            }
        except Exception as exc:  # noqa: BLE001 - fall back instead of failing
            if method == "shap":
                raise ValueError(f"SHAP explanation failed: {exc}") from exc
            reason = "SHAP is not installed" if isinstance(exc, ImportError) else f"SHAP failed ({exc})"
            logger.info("Falling back to permutation importance: %s", reason)
            notes.append(f"{reason}; used permutation importance instead.")

    y = _encode_target(data, target, bundle["classes"])
    if task == "classification":
        scoring = "f1" if len(bundle["classes"]) == 2 else "f1_macro"
    else:
        scoring = "neg_root_mean_squared_error"
    result = permutation_importance(
        pipe, X, y, scoring=scoring, n_repeats=5, random_state=seed, n_jobs=1
    )
    importance = pd.Series(result.importances_mean, index=features)
    return {
        "method": "permutation",
        "explainer": f"permutation_importance ({scoring})",
        "model": report["best_model"],
        "target": target,
        "n_rows_explained": int(len(X)),
        "features": _rows(importance, {}),
        "notes": notes + [
            "Importance is the drop in the score when the column is shuffled; "
            "values at or below 0 mean the model does not rely on the column."
        ],
    }
