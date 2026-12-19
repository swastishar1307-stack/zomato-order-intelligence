"""FastAPI service: ETA, cancellation risk and the support assistant.
Run from the repository root (PowerShell):
    $env:PYTHONPATH = "."
    uvicorn app.main:app --port 8000
The saved pipelines start with src.features.build_features, so the API prepares requests exactly like training did."""
import json
import time
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from app.support import REFUSAL, SIMILARITY_THRESHOLD, SupportAssistant
from guardrails.input_guard import check_input
from guardrails.output_guard import mask_output
from mlops.monitoring import MONITOR, log_prediction
from src.experiments import sha256_of_file
from src.features import CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES

ETA_PATH = "models/eta_pipeline.joblib"
CANCEL_PATH = "models/cancel_pipeline.joblib"
THRESHOLD_PATH = "models/cancel_threshold.json"
STATE = {}


@asynccontextmanager
async def lifespan(app):
    """Load every model ONCE at start-up."""
    STATE["eta"] = joblib.load(ETA_PATH)
    STATE["cancel"] = joblib.load(CANCEL_PATH)
    cfg = json.load(open(THRESHOLD_PATH, encoding="utf-8"))
    STATE["threshold"] = float(cfg["threshold"])
    STATE["versions"] = {
        "eta": "eta-" + sha256_of_file(ETA_PATH)[:8],
        "cancel": "cancel-" + sha256_of_file(CANCEL_PATH)[:8],
    }
    STATE["model_names"] = {"eta": type(STATE["eta"].named_steps["model"]).__name__,
                            "cancel": type(STATE["cancel"].named_steps["model"]).__name__}
    STATE["assistant"] = SupportAssistant()
    yield
    STATE.clear()


app = FastAPI(title="Zomato Order Intelligence API", lifespan=lifespan)


@app.middleware("http")
async def count_errors(request: Request, call_next):
    response = await call_next(request)
    if response.status_code >= 400:
        MONITOR.record_error()
    return response


class OrderRequest(BaseModel):
    """Everything known when an order is placed (the same raw columns the models were trained on)."""
    restaurant_id: int = Field(ge=1, le=240)
    order_ts: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2})?$")
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    prep_time_min: float = Field(ge=0)
    rider_load: int = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(ge=0, le=1)


class SupportRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def _frame(req):
    return pd.DataFrame([req.model_dump()])


@app.get("/")
def welcome():
    return {"message": "Welcome to the Zomato Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"models": {"eta": {"name": STATE["model_names"]["eta"], "version": STATE["versions"]["eta"]},
                       "cancel_risk": {"name": STATE["model_names"]["cancel"], "version": STATE["versions"]["cancel"],
                                       "threshold": STATE["threshold"]}},
            "request_fields": list(OrderRequest.model_fields),
            "numeric_features": NUMERIC_FEATURES, "categorical_features": CATEGORICAL_FEATURES,
            "model_features": MODEL_FEATURES}


@app.post("/predict/eta")
def predict_eta(req: OrderRequest):
    t0 = time.perf_counter()
    eta = float(STATE["eta"].predict(_frame(req))[0])
    ms = (time.perf_counter() - t0) * 1000
    MONITOR.record_prediction(ms)
    log_prediction("/predict/eta", STATE["versions"]["eta"], round(eta, 2), None, ms)
    return {"eta_minutes": eta, "model_version": STATE["versions"]["eta"]}


@app.post("/predict/cancel-risk")
def predict_cancel(req: OrderRequest):
    t0 = time.perf_counter()
    p = float(STATE["cancel"].predict_proba(_frame(req))[0, 1])
    flag = bool(p >= STATE["threshold"])
    ms = (time.perf_counter() - t0) * 1000
    MONITOR.record_prediction(ms, flagged=flag)
    log_prediction("/predict/cancel-risk", STATE["versions"]["cancel"], round(p, 4), round(max(p, 1 - p), 4), ms)
    return {"cancel_probability": p, "flag": flag, "threshold": STATE["threshold"],
            "model_version": STATE["versions"]["cancel"]}


@app.post("/support/ask")
def support_ask(req: SupportRequest):
    t0 = time.perf_counter()
    guard = check_input(req.question)
    decisions = {"input_guard": guard, "similarity": None, "similarity_threshold": SIMILARITY_THRESHOLD,
                 "output_guard": None}
    if guard["blocked"]:
        answer, refused, sources, conf = "I can't help with that request.", True, [], 0.0
    else:
        doc_id, text, sim = STATE["assistant"].retrieve(req.question)
        decisions["similarity"] = round(sim, 4)
        conf = sim
        if sim < SIMILARITY_THRESHOLD:
            answer, refused, sources = REFUSAL, True, []
        else:
            answer, out_info = mask_output(text)
            decisions["output_guard"] = out_info
            refused, sources = False, [doc_id]
    ms = (time.perf_counter() - t0) * 1000
    MONITOR.record_prediction(ms)
    log_prediction("/support/ask", "support-tfidf-v1", "refused" if refused else "answered", round(conf, 4), ms)
    return {"answer": answer, "refused": refused, "sources": sources, "guardrail_decisions": decisions}