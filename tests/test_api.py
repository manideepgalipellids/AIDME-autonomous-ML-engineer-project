import os
import tempfile

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("sqlalchemy")
pytest.importorskip("multipart")

_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ["DATA_DIR"] = _tmp
os.environ.pop("OPENAI_API_KEY", None)
try:  # use the real LangGraph engine whenever it is installed
    import langgraph  # noqa: F401

    os.environ["PIPELINE_ENGINE"] = "langgraph"
except ImportError:
    os.environ["PIPELINE_ENGINE"] = "python"

from fastapi.testclient import TestClient  # noqa: E402

from backend.main import app  # noqa: E402

CSV = b"id,tenure,churn\n1,5,Yes\n2,8,No\n3,12,No\n4,3,Yes\n5,40,No\n"


@pytest.fixture()
def client():
    with TestClient(app) as c:  # context manager runs the lifespan (creates tables)
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_upload_profile_list_get_delete(client):
    resp = client.post("/datasets", files={"file": ("tiny.csv", CSV, "text/csv")})
    assert resp.status_code == 201
    body = resp.json()
    assert body["n_rows"] == 5
    assert body["summary_source"] == "rules"
    assert body["profile"]["candidate_targets"][0]["column"] == "churn"

    ds_id = body["id"]
    assert any(d["id"] == ds_id for d in client.get("/datasets").json())
    assert client.get(f"/datasets/{ds_id}").status_code == 200

    assert client.delete(f"/datasets/{ds_id}").status_code == 204
    assert client.get(f"/datasets/{ds_id}").status_code == 404


def test_rejects_unsupported_type(client):
    resp = client.post("/datasets", files={"file": ("x.exe", b"abc", "application/octet-stream")})
    assert resp.status_code == 415


def test_rejects_empty_file(client):
    resp = client.post("/datasets", files={"file": ("empty.csv", b"", "text/csv")})
    assert resp.status_code == 422


def _prep_csv(n: int = 120) -> bytes:
    lines = ["customer_id,tenure,charges,plan,churn"]
    for i in range(n):
        plan = ["basic", "pro", "team"][i % 3]
        churn = "Yes" if (i * 7) % 10 < 3 else "No"
        lines.append(f"C{i},{i % 60 + 1},{50 + (i * 13) % 40}.5,{plan},{churn}")
    return ("\n".join(lines) + "\n").encode()


def _upload(client, content: bytes = None) -> str:
    resp = client.post(
        "/datasets", files={"file": ("prep.csv", content or _prep_csv(), "text/csv")}
    )
    assert resp.status_code == 201
    return resp.json()["id"]


def test_prepare_success_download_and_cleanup(client):
    ds_id = _upload(client)
    resp = client.post(f"/datasets/{ds_id}/prepare", json={})
    assert resp.status_code == 200
    run = resp.json()
    assert run["status"] == "succeeded"
    assert run["target"] == "churn" and run["task"] == "classification"
    assert run["has_output"] is True
    assert run["report"]["validation"]["passed"] is True

    csv = client.get(f"/prepared/{run['id']}/download")
    assert csv.status_code == 200
    header = csv.text.splitlines()[0]
    assert "churn" in header and "customer_id" not in header  # identifier dropped

    listed = client.get(f"/datasets/{ds_id}/prepared").json()
    assert [r["id"] for r in listed] == [run["id"]]

    assert client.delete(f"/datasets/{ds_id}").status_code == 204
    assert client.get(f"/prepared/{run['id']}").status_code == 404


def test_prepare_unknown_target_reports_failure(client):
    ds_id = _upload(client)
    resp = client.post(f"/datasets/{ds_id}/prepare", json={"target": "nope"})
    assert resp.status_code == 200
    run = resp.json()
    assert run["status"] == "failed"
    assert run["has_output"] is False
    assert "was not found" in run["report"]["errors"][0]
    assert client.get(f"/prepared/{run['id']}/download").status_code == 404


def test_prepare_unknown_dataset_is_404(client):
    assert client.post("/datasets/does-not-exist/prepare", json={}).status_code == 404


def test_prepare_rejects_invalid_task(client):
    ds_id = _upload(client)
    resp = client.post(f"/datasets/{ds_id}/prepare", json={"task": "clustering"})
    assert resp.status_code == 422


def test_train_download_and_guard(client):
    ds_id = _upload(client, _prep_csv(240))
    run = client.post(f"/datasets/{ds_id}/prepare", json={}).json()
    assert run["status"] == "succeeded"

    resp = client.post(f"/prepared/{run['id']}/train", json={"cv_folds": 3})
    assert resp.status_code == 200
    tr = resp.json()
    assert tr["status"] == "succeeded"
    assert tr["report"]["best_model"] and tr["has_model"]
    assert client.get(f"/training/{tr['id']}/model").status_code == 200
    assert len(client.get(f"/prepared/{run['id']}/training").json()) == 1

    # a failed preparation cannot be trained on
    bad = client.post(f"/datasets/{ds_id}/prepare", json={"target": "nope"}).json()
    assert client.post(f"/prepared/{bad['id']}/train", json={}).status_code == 409

    assert client.delete(f"/datasets/{ds_id}").status_code == 204
    assert client.get(f"/training/{tr['id']}/model").status_code == 404


def _trained(client):
    ds_id = _upload(client, _prep_csv(240))
    run = client.post(f"/datasets/{ds_id}/prepare", json={}).json()
    tr = client.post(f"/prepared/{run['id']}/train", json={"cv_folds": 3}).json()
    assert tr["status"] == "succeeded"
    return ds_id, tr


def test_explain_is_cached_and_cleaned_up(client):
    ds_id, tr = _trained(client)
    assert client.get(f"/training/{tr['id']}/explanation").status_code == 404

    resp = client.post(f"/training/{tr['id']}/explain", json={"method": "permutation"})
    assert resp.status_code == 200
    ex = resp.json()
    assert ex["method"] == "permutation"
    names = {f["feature"] for f in ex["report"]["features"]}
    assert names <= {"tenure", "charges", "plan"} and names

    # second call returns the cached result, refresh recomputes
    again = client.post(f"/training/{tr['id']}/explain", json={}).json()
    assert again["report"] == ex["report"]
    assert client.get(f"/training/{tr['id']}/explanation").status_code == 200
    assert client.post(
        f"/training/{tr['id']}/explain", json={"method": "permutation", "refresh": True}
    ).status_code == 200

    assert client.post("/training/nope/explain", json={}).status_code == 404
    assert client.delete(f"/datasets/{ds_id}").status_code == 204
    assert client.get(f"/training/{tr['id']}/explanation").status_code == 404


def test_review_pending_approve_reject(client):
    ds_id, tr = _trained(client)
    assert tr["review"]["decision"] == "pending"

    resp = client.post(f"/training/{tr['id']}/review", json={"decision": "maybe"})
    assert resp.status_code == 422

    note = "Explanations look sensible."
    if tr["report"]["beats_baseline"] is False:  # approval without a reason is refused
        refused = client.post(f"/training/{tr['id']}/review", json={"decision": "approved"})
        assert refused.status_code == 422
    resp = client.post(
        f"/training/{tr['id']}/review", json={"decision": "approved", "note": note}
    )
    assert resp.status_code == 200
    assert resp.json()["review"]["decision"] == "approved"
    assert client.get(f"/training/{tr['id']}").json()["review"]["note"] == note

    # a decision can be changed, and the list shows the latest one
    client.post(f"/training/{tr['id']}/review", json={"decision": "rejected"})
    listed = client.get(f"/prepared/{tr['prepared_run_id']}/training").json()
    assert listed[0]["review"]["decision"] == "rejected"

    assert client.delete(f"/datasets/{ds_id}").status_code == 204
    assert client.get(f"/training/{tr['id']}").status_code == 404


def _new_rows_csv(n: int = 120, shift: int = 0) -> bytes:
    lines = ["customer_id,tenure,charges,plan,churn"]
    for i in range(n):
        plan = ["basic", "pro", "team"][i % 3]
        churn = "Yes" if (i * 7) % 10 < 3 else "No"
        lines.append(f"N{i},{i % 60 + 1 + shift},{50 + (i * 13) % 40 + shift}.5,{plan},{churn}")
    return ("\n".join(lines) + "\n").encode()


def test_predict_needs_approval_then_scores_and_checks_drift(client):
    ds_id, tr = _trained(client)
    files = {"file": ("new.csv", _new_rows_csv(), "text/csv")}

    # not approved yet: predictions are refused, but a drift check is allowed
    assert client.post(f"/training/{tr['id']}/predict", files=files).status_code == 409
    drift = client.post(f"/training/{tr['id']}/drift", files=files)
    assert drift.status_code == 200
    assert drift.json()["drift"]["status"] in {"stable", "moderate"}

    client.post(f"/training/{tr['id']}/review",
                json={"decision": "approved", "note": "Test approval."})
    resp = client.post(f"/training/{tr['id']}/predict", files=files)
    assert resp.status_code == 200
    body = resp.json()
    assert body["n_rows"] == 120 and len(body["predictions"]) == 120
    assert set(body["summary"]) <= {"Yes", "No"}
    assert body["live_metrics"]["n_labelled"] == 120  # the file had the churn column
    assert body["drift"]["n_current"] == 120

    shifted = {"file": ("shifted.csv", _new_rows_csv(shift=200), "text/csv")}
    assert client.post(
        f"/training/{tr['id']}/drift", files=shifted
    ).json()["drift"]["status"] == "significant"

    missing = {"file": ("bad.csv", b"customer_id,plan\nN1,basic\n", "text/csv")}
    assert client.post(f"/training/{tr['id']}/predict", files=missing).status_code == 422
    wrong_type = {"file": ("x.exe", b"abc", "application/octet-stream")}
    assert client.post(f"/training/{tr['id']}/predict", files=wrong_type).status_code == 415

    assert client.delete(f"/datasets/{ds_id}").status_code == 204
    assert client.post(f"/training/{tr['id']}/predict", files=files).status_code == 404
