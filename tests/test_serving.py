import numpy as np
import pandas as pd
import pytest

from ml_engine.serving import MAX_PREDICT_ROWS, clean_for_prediction, predict_new_data
from ml_engine.training import train_models

PLAN = {"numeric_as_text": ["charges"], "datetime_as_text": ["signup"]}


def _train_df(n=300, seed=0):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, n)
    return pd.DataFrame(
        {
            "tenure": tenure,
            "charges": rng.normal(60, 10, n).round(2),
            "plan": rng.choice(["Basic", "Pro"], n),
            "signup_year": rng.integers(2018, 2024, n).astype(float),
            "signup_month": rng.integers(1, 13, n).astype(float),
            "signup_weekday": rng.integers(0, 7, n).astype(float),
            "churn": np.where(tenure < 24, "Yes", "No"),
        }
    )


def _bundle(df):
    r = train_models(df, "churn", "classification", cv_folds=3)
    return {"model": r["model"], "feature_names": r["feature_names"],
            "classes": r["classes"], "report": r["report"]}


def _raw_rows():
    return pd.DataFrame(
        {
            "tenure": [2, 60, 5],
            "charges": [" 55.5", "70", "oops"],
            "plan": ["basic ", "PRO", "Gold"],
            "signup": ["2021-03-04", "2019-11-30", ""],
            "extra_column": [1, 2, 3],
        }
    )


def test_cleaning_matches_training_format():
    ref = _train_df()
    X, notes = clean_for_prediction(_raw_rows(), PLAN, ref, list(ref.columns[:-1]))
    assert list(X.columns) == list(ref.columns[:-1])  # extra column dropped, order kept
    assert X["plan"].tolist()[:2] == ["Basic", "Pro"]  # spelling of the training data
    assert X["charges"].dtype == float and np.isnan(X.loc[2, "charges"])
    assert X.loc[0, "signup_year"] == 2021 and np.isnan(X.loc[2, "signup_year"])
    assert any("not numbers" in n for n in notes)
    assert any("not seen in training" in n for n in notes)


def test_single_row_works():
    ref = _train_df()
    out = predict_new_data(_bundle(ref), _raw_rows().iloc[:1], PLAN, ref)
    assert out["result"]["n_rows"] == 1
    assert out["result"]["predictions"][0]["prediction"] == "Yes"  # tenure 2 -> churn


def test_live_metrics_when_target_is_present():
    ref = _train_df()
    new = _raw_rows().assign(churn=["yes", "No", "Yes"])
    res = predict_new_data(_bundle(ref), new, PLAN, ref)["result"]
    assert res["live_metrics"]["n_labelled"] == 3
    assert 0 <= res["live_metrics"]["accuracy"] <= 1
    assert sum(res["summary"].values()) == 3
    assert all(0.5 <= p["probability"] <= 1 for p in res["predictions"])


def test_bad_input_raises_value_error():
    ref = _train_df()
    bundle = _bundle(ref)
    with pytest.raises(ValueError):
        predict_new_data(bundle, _raw_rows().drop(columns="tenure"), PLAN, ref)
    with pytest.raises(ValueError):
        predict_new_data(bundle, _raw_rows().iloc[:0], PLAN, ref)
    big = pd.concat([_raw_rows()] * (MAX_PREDICT_ROWS // 3 + 1), ignore_index=True)
    with pytest.raises(ValueError):
        predict_new_data(bundle, big, PLAN, ref)
