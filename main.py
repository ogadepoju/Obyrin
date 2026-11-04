"""
Obyrin -- PCOS risk screening API.

Loads one versioned bundle (model_bundle.pkl, produced by train_ichi.py) at
startup and serves stateless predictions. Requests are validated against the
feature schema stored in the bundle: unknown or missing features are rejected
instead of being silently imputed. Nothing is written to disk or logged.
"""

import math

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

bundle = joblib.load("model_bundle.pkl")
IMPUTER = bundle["imputer"]
SCALER = bundle.get("scaler")
MODEL = bundle["model"]
MODEL_NAME = bundle.get("model_name", "Logistic Regression")
THRESHOLD = float(bundle["threshold"])
FEATURES = list(bundle["feature_names"])
RANGES = bundle.get("feature_ranges", {})
VERSION = bundle.get("version", "unversioned")

# Allow some slack beyond the training range; reject only clearly impossible values.
RANGE_SLACK = 0.5

app = FastAPI(title="Obyrin - PCOS Risk Screening", version=VERSION)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _norm(name: str) -> str:
    return " ".join(str(name).split())


class PredictRequest(BaseModel):
    features: dict


@app.get("/", response_class=HTMLResponse)
def index():
    with open("templates/index.html", encoding="utf-8") as f:
        return f.read()


@app.get("/google76af76726b24800a.html", include_in_schema=False)
def google_verification():
    return FileResponse("google76af76726b24800a.html", media_type="text/html")


@app.get("/api/info")
def info():
    return {"model": MODEL_NAME, "threshold": THRESHOLD,
            "features": FEATURES, "version": VERSION}


@app.post("/api/predict")
def predict(req: PredictRequest):
    sent = {_norm(k): v for k, v in req.features.items()}
    expected = {_norm(f) for f in FEATURES}

    missing = sorted(expected - set(sent))
    unknown = sorted(set(sent) - expected)
    if missing or unknown:
        raise HTTPException(422, {"error": "schema mismatch", "missing": missing,
                                  "unknown": unknown, "version": VERSION})

    row = []
    for f in FEATURES:
        try:
            v = float(sent[_norm(f)])
        except (TypeError, ValueError):
            raise HTTPException(422, {"error": f"'{f}' must be a number"})
        if math.isnan(v) or math.isinf(v):
            raise HTTPException(422, {"error": f"'{f}' must be finite"})
        if f in RANGES:
            lo, hi = RANGES[f]
            span = (hi - lo) or 1.0
            if v < lo - RANGE_SLACK * span or v > hi + RANGE_SLACK * span:
                raise HTTPException(422, {"error": f"'{f}'={v} is outside the plausible range"})
        row.append(v)

    x = IMPUTER.transform(pd.DataFrame([row], columns=FEATURES))
    if SCALER is not None:
        x = SCALER.transform(x)
    p = float(MODEL.predict_proba(x)[0, 1])
    pred = int(p >= THRESHOLD)
    return {"prediction": pred,
            "label": "Elevated Risk" if pred else "Lower Risk",
            "probability": [round(1 - p, 4), round(p, 4)],  # [no PCOS, PCOS]
            "threshold_used": THRESHOLD,
            "model": MODEL_NAME,
            "model_version": VERSION}
