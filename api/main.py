"""Uplift scoring service.  Run: uvicorn api.main:app --reload"""
import json, os, sqlite3, time
from contextlib import contextmanager
from pathlib import Path
from typing import List, Literal, Union

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import MODELS_DIR, ROOT
from src.data import build_features
from src.decision import decide, expected_profit, is_holdout

MODEL_PATH = Path(os.getenv("MODEL_PATH", MODELS_DIR / "uplift_bundle.joblib"))
LOG_PATH = Path(os.getenv("PRED_LOG_PATH", ROOT / "logs" / "predictions.db"))

app = FastAPI(title="Uplift Retention Targeting API", version="1.0.0",
              description="Scores customers by incremental effect of a contact, decides contact / do-not-contact by expected profit, "
                          "and keeps a permanent random holdout so real uplift stays measurable.")
_bundle = None


def bundle():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


class Customer(BaseModel):
    customer_id: Union[int, str]
    recency: int = Field(..., ge=1, le=12, description="Months since last purchase")
    history: float = Field(..., ge=0, description="Dollars spent in the past year")
    mens: Literal[0, 1]
    womens: Literal[0, 1]
    newbie: Literal[0, 1]
    zip_code: Literal["Rural", "Surburban", "Urban"]
    channel: Literal["Phone", "Web", "Multichannel"]


class Decision(BaseModel):
    customer_id: Union[int, str]
    uplift: float
    expected_profit: float
    decision: Literal["contact", "do_not_contact", "holdout_control"]
    model_version: str


@contextmanager
def _db():
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(LOG_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS predictions(ts REAL, customer_id TEXT, features TEXT, uplift REAL,
                   expected_profit REAL, decision TEXT, holdout INTEGER, model_version TEXT)""")
    try:
        yield con; con.commit()
    finally:
        con.close()


def _score(customers: List[Customer]) -> List[Decision]:
    b = bundle()
    raw = pd.DataFrame([c.model_dump() for c in customers])
    X = build_features(raw)[b["feature_columns"]]
    u = b["model"].predict(X)
    out, rows = [], []
    for c, ui in zip(customers, u):
        ho = is_holdout(c.customer_id, b["holdout_rate"])
        ep = expected_profit(float(ui), b["margin"], b["value_per_visit"], b["offer_cost"])
        d = decide(float(ui), b["margin"], b["value_per_visit"], b["offer_cost"], ho)
        out.append(Decision(customer_id=c.customer_id, uplift=float(ui), expected_profit=ep, decision=d, model_version=b["version"]))
        rows.append((time.time(), str(c.customer_id), json.dumps(c.model_dump()), float(ui), ep, d, int(ho), b["version"]))
    with _db() as con:     # every prediction is logged: monitoring needs it
        con.executemany("INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?)", rows)
    return out


@app.get("/health")
def health():
    try:
        b = bundle()
        return {"status": "ok", "model": b["model_name"], "version": b["version"]}
    except Exception as e:                                   # pragma: no cover
        raise HTTPException(503, f"model not loaded: {e}")


@app.get("/model_info")
def model_info():
    b = bundle()
    return {k: b[k] for k in ["model_name", "version", "margin", "offer_cost", "value_per_visit", "holdout_rate"]}


@app.post("/score", response_model=Decision)
def score(customer: Customer):
    return _score([customer])[0]


@app.post("/score_batch", response_model=List[Decision])
def score_batch(customers: List[Customer]):
    if not 1 <= len(customers) <= 5000:
        raise HTTPException(422, "batch size must be between 1 and 5000")
    return _score(customers)
