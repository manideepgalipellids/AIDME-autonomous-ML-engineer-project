"""Data drift: does new data look like the data the model was trained on? (Phase 5)

For every feature column the new data ("current") is compared with the
prepared training data ("reference") using the Population Stability Index:

    PSI = sum over buckets of (cur% - ref%) * ln(cur% / ref%)

Numeric columns are bucketed by the reference deciles, categorical columns by
category (unseen categories share one bucket). Common reading: PSI < 0.1
stable, 0.1 to 0.25 moderate shift, > 0.25 significant shift.

Missing values are checked separately: PSI over-reacts to a bucket that is empty
on one side, so a column whose missing rate changes by 10 percentage points or
more is marked at least "moderate" (20 points or more: "significant").
Numeric columns also get a two-sample Kolmogorov-Smirnov p-value.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

MODERATE, SIGNIFICANT = 0.1, 0.25
EPS = 1e-4
MIN_ROWS = 30
MISSING_MODERATE, MISSING_SIGNIFICANT = 10.0, 20.0  # percentage points


def _psi(ref_counts: np.ndarray, cur_counts: np.ndarray) -> float:
    ref = ref_counts / max(ref_counts.sum(), 1)
    cur = cur_counts / max(cur_counts.sum(), 1)
    ref, cur = np.clip(ref, EPS, None), np.clip(cur, EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def _status(psi: float) -> str:
    if psi > SIGNIFICANT:
        return "significant"
    return "moderate" if psi > MODERATE else "stable"


def _numeric(ref: pd.Series, cur: pd.Series) -> dict[str, Any]:
    r, c = ref.dropna().to_numpy(dtype=float), cur.dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(r, np.linspace(0, 1, 11))) if len(r) else np.array([])
    edges = np.concatenate([[-np.inf], edges[1:-1], [np.inf]]) if len(edges) > 2 else np.array([-np.inf, np.inf])
    ref_counts = np.histogram(r, edges)[0]
    cur_counts = np.histogram(c, edges)[0]
    out: dict[str, Any] = {
        "type": "numeric",
        "psi": round(_psi(ref_counts, cur_counts), 4),
        "mean_reference": round(float(r.mean()), 4) if len(r) else None,
        "mean_current": round(float(c.mean()), 4) if len(c) else None,
    }
    out["ks_pvalue"] = round(float(ks_2samp(r, c).pvalue), 4) if len(r) > 1 and len(c) > 1 else None
    return out


def _categorical(ref: pd.Series, cur: pd.Series) -> dict[str, Any]:
    r, c = ref.astype("string"), cur.astype("string")
    known = list(r.dropna().unique())
    buckets = known + ["__unseen__"]

    def counts(s: pd.Series) -> np.ndarray:
        s = s.dropna()
        labelled = s.where(s.isin(known), "__unseen__")
        return labelled.value_counts().reindex(buckets, fill_value=0).to_numpy(dtype=float)

    unseen = sorted(set(c.dropna()) - set(known))
    return {
        "type": "categorical",
        "psi": round(_psi(counts(r), counts(c)), 4),
        "new_categories": unseen[:10],
    }


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    """Per-column and overall drift of ``current`` against ``reference``."""
    missing = [c for c in columns if c not in reference or c not in current]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    if current.empty:
        raise ValueError("No rows to compare.")

    rows: list[dict[str, Any]] = []
    notes: list[str] = []
    for col in columns:
        ref, cur = reference[col], current[col]
        stats = _numeric(ref, cur) if pd.api.types.is_numeric_dtype(ref) else _categorical(ref, cur)
        miss_ref = round(100 * float(ref.isna().mean()), 1)
        miss_cur = round(100 * float(cur.isna().mean()), 1)
        status = _status(stats["psi"])
        jump = abs(miss_cur - miss_ref)
        rank = ["stable", "moderate", "significant"]
        if jump >= MISSING_MODERATE:
            by_missing = "significant" if jump >= MISSING_SIGNIFICANT else "moderate"
            status = max(status, by_missing, key=rank.index)
            notes.append(f"'{col}': missing values went from {miss_ref}% to {miss_cur}%.")
        stats.update(
            column=col,
            status=status,
            missing_reference_pct=miss_ref,
            missing_current_pct=miss_cur,
        )
        rows.append(stats)
    rank = {"significant": 0, "moderate": 1, "stable": 2}
    rows.sort(key=lambda r: (rank[r["status"]], -r["psi"]))

    significant = [r["column"] for r in rows if r["status"] == "significant"]
    moderate = [r["column"] for r in rows if r["status"] == "moderate"]
    overall = "significant" if significant else "moderate" if moderate else "stable"
    if significant:
        notes.insert(0, 
            f"New data differs a lot in: {', '.join(significant)}. "
            "Predictions may be less reliable; consider retraining on recent data."
        )
    if len(current) < MIN_ROWS:
        notes.append(f"Only {len(current)} rows: drift numbers are rough with so few rows.")
    return {
        "status": overall,
        "n_reference": int(len(reference)),
        "n_current": int(len(current)),
        "n_significant": len(significant),
        "n_moderate": len(moderate),
        "columns": rows,
        "notes": notes,
        "thresholds": {"moderate": MODERATE, "significant": SIGNIFICANT, "metric": "PSI"},
    }
