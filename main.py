"""
Obyrin -- PCOS risk screening API.

Loads one versioned bundle (model_bundle.pkl, produced by train_ichi.py) at
startup and serves stateless predictions. Every request is validated against
the feature domains stored in the bundle:

  * the feature set must match exactly (no missing or unknown names);
  * yes/no and cycle answers must be one of their exact coded values;
  * numeric answers must be finite and inside physiological plausibility bounds;
  * age must be inside the range the model was developed for (18-48);
  * weight and BMI must agree on a plausible adult height (catches lb sent as kg).

Plausible values beyond the range seen in training (e.g. BMI above ~39) are
accepted but clipped to the training range before scoring, so the linear model
does not extrapolate; the response lists them in `outside_training_range` and
the client tells the user the result is less certain.

Answers are not written to disk or logged by this application. The hosting
platform keeps standard access logs (time, IP address, path), not request bodies.
"""

import math

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

bundle = joblib.load("model_bundle.pkl")
IMPUTER = bundle["imputer"]  # validation guarantees no missing values; kept for pipeline parity
SCALER = bundle.get("scaler")
MODEL = bundle["model"]
MODEL_NAME = bundle.get("model_name", "Logistic Regression")
THRESHOLD = float(bundle["threshold"])
FEATURES = list(bundle["feature_names"])
DOMAINS = bundle["feature_domains"]
HEIGHT = DOMAINS.get("_implied_height_m")
AGE = DOMAINS.get("Age (yrs)", {})
VERSION = bundle.get("version", "unversioned")

app = FastAPI(title="Obyrin - PCOS Risk Screening", version=VERSION)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"],
                   allow_headers=["*"])


def _norm(name: str) -> str:
    return " ".join(str(name).split())


def _reject(msg: str, **extra):
    raise HTTPException(422, {"error": msg, "version": VERSION, **extra})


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
    return {"model": MODEL_NAME, "threshold": THRESHOLD, "features": FEATURES,
            "age_range": [AGE.get("min"), AGE.get("max")], "version": VERSION}


@app.post("/api/predict")
def predict(req: PredictRequest):
    sent = {_norm(k): v for k, v in req.features.items()}
    expected = {_norm(f) for f in FEATURES}
    missing = sorted(expected - set(sent))
    unknown = sorted(set(sent) - expected)
    if missing or unknown:
        _reject("schema mismatch", missing=missing, unknown=unknown)

    row = {}
    for f in FEATURES:
        raw = sent[_norm(f)]
        if raw is None or isinstance(raw, bool):
            _reject(f"'{f}' must be a number")
        try:
            v = float(raw)
        except (TypeError, ValueError):
            _reject(f"'{f}' must be a number")
        if math.isnan(v) or math.isinf(v):
            _reject(f"'{f}' must be finite")
        d = DOMAINS[f]
        if d["type"] == "categorical":
            if v not in [float(x) for x in d["values"]]:
                _reject(f"'{f}' must be one of {d['values']}")
        elif not d["min"] <= v <= d["max"]:
            if f == "Age (yrs)":
                _reject("age outside the range this tool was developed for",
                        age_range=[d["min"], d["max"]])
            _reject(f"'{f}'={v} is outside the plausible range [{d['min']}, {d['max']}]")
        row[f] = v

    if HEIGHT and "BMI" in row and "Weight (Kg)" in row:
        h = math.sqrt(row["Weight (Kg)"] / row["BMI"])
        if not HEIGHT["min"] <= h <= HEIGHT["max"]:
            _reject(f"weight and BMI are inconsistent (implied height {h:.2f} m); "
                    "check that weight is in kilograms")

    outside = []
    for f in FEATURES:
        d = DOMAINS[f]
        if d["type"] == "numeric" and f != "Age (yrs)" and not d["train_min"] <= row[f] <= d["train_max"]:
            outside.append(f)
            row[f] = min(max(row[f], d["train_min"]), d["train_max"])

    x = IMPUTER.transform(pd.DataFrame([[row[f] for f in FEATURES]], columns=FEATURES))
    if SCALER is not None:
        x = SCALER.transform(x)
    p = float(MODEL.predict_proba(x)[0, 1])
    pred = int(p >= THRESHOLD)
    return {"prediction": pred,
            "label": "Elevated Risk" if pred else "Lower Risk",
            "probability": [round(1 - p, 4), round(p, 4)],  # [no PCOS, PCOS]
            "threshold_used": THRESHOLD,
            "model": MODEL_NAME,
            "model_version": VERSION,
            "outside_training_range": outside}
