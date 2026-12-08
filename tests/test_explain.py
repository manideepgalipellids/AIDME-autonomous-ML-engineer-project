import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from ml_engine.explain import explain_model, source_columns
from ml_engine.preprocessing import build_preprocessor
from ml_engine.training import candidate_models, train_models


def _df(n=300, seed=0):
    """x1 drives the target; x2 and plan are noise. x2 has missing values."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "x1": x1,
            "x2": rng.normal(size=n),
            "plan": rng.choice(["a", "b", "c"], n),
            "y": np.where(x1 + 0.3 * rng.normal(size=n) > 0, "Yes", "No"),
        }
    )
    df.loc[:20, "x2"] = np.nan
    return df


def _bundle(df, model_name=None):
    result = train_models(df, "y", "classification", cv_folds=3)
    bundle = {
        "model": result["model"],
        "feature_names": result["feature_names"],
        "classes": result["classes"],
        "report": dict(result["report"]),
    }
    if model_name:  # force a specific model type
        X, y = df.drop(columns="y"), (df["y"] == "Yes").astype(int)
        est = candidate_models("classification", 42)[model_name]
        bundle["model"] = Pipeline([("prep", build_preprocessor(X)), ("model", est)]).fit(X, y)
        bundle["report"]["best_model"] = model_name
    return bundle


def test_source_columns_maps_back_to_original_columns():
    df = _df()
    prep = build_preprocessor(df.drop(columns="y")).fit(df.drop(columns="y"))
    # x2 has a missing-indicator; plan is one-hot encoded into three columns
    assert source_columns(prep) == ["x1", "x2", "x2", "plan", "plan", "plan"]


def test_permutation_finds_the_real_signal():
    e = explain_model(_bundle(_df()), _df(), method="permutation")
    assert e["method"] == "permutation"
    assert e["features"][0]["feature"] == "x1"
    assert {f["feature"] for f in e["features"]} == {"x1", "x2", "plan"}
    assert sum(f["share_pct"] for f in e["features"]) == pytest.approx(100, abs=0.5)


@pytest.mark.parametrize("model_name", ["logistic_regression", "random_forest"])
def test_shap_finds_the_real_signal(model_name):
    pytest.importorskip("shap")
    e = explain_model(_bundle(_df(), model_name), _df(), method="shap")
    assert e["method"] == "shap"
    assert e["features"][0]["feature"] == "x1"
    assert e["features"][0]["direction"] == "higher increases"  # higher x1 -> more "Yes"
    assert {f["feature"] for f in e["features"]} == {"x1", "x2", "plan"}


def test_auto_always_returns_an_explanation():
    e = explain_model(_bundle(_df()), _df())
    assert e["method"] in {"shap", "permutation"}
    assert e["features"][0]["feature"] == "x1"


def test_samples_large_data():
    df = _df(n=800)
    e = explain_model(_bundle(df), df, method="permutation", max_rows=200)
    assert e["n_rows_explained"] == 200


def test_bad_input_raises_value_error():
    bundle = _bundle(_df())
    with pytest.raises(ValueError):
        explain_model(bundle, _df().drop(columns="x1"))
    with pytest.raises(ValueError):
        explain_model(bundle, _df(), method="magic")
