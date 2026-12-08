import sqlite3
import pytest
from fastapi.testclient import TestClient

GOOD = {"customer_id": 101, "recency": 2, "history": 300.0, "mens": 1, "womens": 1, "newbie": 0, "zip_code": "Urban", "channel": "Web"}


@pytest.fixture()
def client(bundle_path, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(bundle_path)); monkeypatch.setenv("PRED_LOG_PATH", str(tmp_path / "p.db"))
    import importlib, api.main as m
    importlib.reload(m)
    return TestClient(m.app), tmp_path / "p.db"


def test_health_and_model_info(client):
    c, _ = client
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/model_info").json()["margin"] == 0.4


def test_score_returns_valid_decision_and_logs_it(client):
    c, db = client
    r = c.post("/score", json={**GOOD, "customer_id": "abc-not-holdout-1"}).json()
    assert r["decision"] in {"contact", "do_not_contact", "holdout_control"} and -1 < r["uplift"] < 1
    assert sqlite3.connect(db).execute("select count(*) from predictions").fetchone()[0] == 1


def test_validation_rejects_bad_input(client):
    c, _ = client
    assert c.post("/score", json={**GOOD, "recency": 99}).status_code == 422
    assert c.post("/score", json={**GOOD, "zip_code": "Mars"}).status_code == 422
    assert c.post("/score", json={k: v for k, v in GOOD.items() if k != "history"}).status_code == 422


def test_holdout_customers_are_never_contacted(client):
    from src.decision import is_holdout
    c, _ = client
    ids = [i for i in range(400) if is_holdout(i)][:10]
    out = c.post("/score_batch", json=[{**GOOD, "customer_id": i} for i in ids]).json()
    assert len(out) == 10 and all(o["decision"] == "holdout_control" for o in out)


def test_scoring_is_deterministic(client):
    c, _ = client
    a, b = c.post("/score", json=GOOD).json(), c.post("/score", json=GOOD).json()
    assert a == b
