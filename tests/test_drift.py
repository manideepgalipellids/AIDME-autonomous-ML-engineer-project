import numpy as np
import pandas as pd
import pytest

from monitoring.drift import drift_report


def _df(n=1000, seed=0, shift=0.0, plans=("a", "b", "c")):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {"x": rng.normal(loc=shift, size=n), "plan": rng.choice(list(plans), n)}
    )


def _status(report, col):
    return next(c for c in report["columns"] if c["column"] == col)["status"]


def test_same_distribution_is_stable():
    r = drift_report(_df(seed=0), _df(n=300, seed=1), ["x", "plan"])
    assert r["status"] == "stable"
    assert all(c["psi"] < 0.1 for c in r["columns"])


def test_shifted_numeric_column_is_significant():
    r = drift_report(_df(seed=0), _df(n=300, seed=1, shift=1.5), ["x", "plan"])
    assert _status(r, "x") == "significant"
    assert _status(r, "plan") == "stable"
    assert r["status"] == "significant" and r["columns"][0]["column"] == "x"
    assert r["columns"][0]["ks_pvalue"] < 0.01


def test_new_category_is_detected():
    r = drift_report(_df(seed=0), _df(n=300, seed=1, plans=("a", "zzz")), ["plan"])
    col = r["columns"][0]
    assert col["new_categories"] == ["zzz"] and col["status"] == "significant"


def test_missing_values_are_judged_by_rate_change():
    ref, cur = _df(seed=0), _df(n=300, seed=1)
    ref.loc[:50, "x"] = np.nan  # ~5% missing in training only: not drift
    assert _status(drift_report(ref, cur, ["x"]), "x") == "stable"
    cur.loc[:120, "x"] = np.nan  # 40% missing in new data: drift
    r = drift_report(ref, cur, ["x"])
    assert _status(r, "x") == "significant"
    assert any("missing values" in n for n in r["notes"])


def test_small_batch_gets_a_warning():
    r = drift_report(_df(), _df(n=5, seed=3), ["x"])
    assert any("rough" in n for n in r["notes"])


def test_bad_input_raises_value_error():
    with pytest.raises(ValueError):
        drift_report(_df(), _df().drop(columns="plan"), ["plan"])
    with pytest.raises(ValueError):
        drift_report(_df(), _df().iloc[:0], ["x"])
