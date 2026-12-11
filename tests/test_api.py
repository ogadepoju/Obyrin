"""
Fault-injection tests for the Obyrin API.

Run from the repository root:   python -m pytest -q tests/test_api.py
(or `python tests/test_api.py` for a plain summary table).

Each case sends a malformed or implausible request and checks that the API
rejects it with HTTP 422 instead of returning a risk label. A small set of
valid requests checks that rejection is not over-eager and that predictions are
reproducible.
"""

import copy
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.chdir(os.path.join(os.path.dirname(__file__), ".."))

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402

client = TestClient(main.app)

VALID = {
    "Age (yrs)": 27, "Weight (Kg)": 64.9, "BMI": 24.6, "Cycle(R/I)": 2,
    "Cycle length(days)": 5, "Weight gain(Y/N)": 0, "hair growth(Y/N)": 0,
    "Skin darkening (Y/N)": 0, "Hair loss(Y/N)": 0, "Pimples(Y/N)": 0, "Fast food (Y/N)": 0,
}


def with_(**kw):
    d = copy.deepcopy(VALID)
    for k, v in kw.items():
        d[k.replace("__", " ")] = v
    return d


def set_(key, val):
    d = copy.deepcopy(VALID)
    d[key] = val
    return d


def drop(key):
    d = copy.deepcopy(VALID)
    d.pop(key)
    return d


def extra(key, val):
    d = copy.deepcopy(VALID)
    d[key] = val
    return d


# (category, description, payload) -- every one must be rejected with 422.
FAULTS = [
    ("schema", "missing feature (BMI)", drop("BMI")),
    ("schema", "missing feature (cycle)", drop("Cycle(R/I)")),
    ("schema", "unknown extra feature", extra("Height(Cm)", 160)),
    ("schema", "lab value sent (AMH)", extra("AMH(ng/mL)", 4.2)),
    ("schema", "empty feature dict", {}),
    ("type", "string value", set_("Age (yrs)", "twenty")),
    ("type", "null value", set_("BMI", None)),
    ("type", "boolean value", set_("Pimples(Y/N)", True)),
    ("type", "list value", set_("Weight (Kg)", [60])),
    ("non-finite", "NaN", set_("BMI", float("nan"))),
    ("non-finite", "infinity", set_("Weight (Kg)", float("inf"))),
    ("non-finite", "-infinity", set_("Cycle length(days)", float("-inf"))),
    ("categorical", "cycle code 3", set_("Cycle(R/I)", 3)),
    ("categorical", "cycle code 5 (raw data artefact)", set_("Cycle(R/I)", 5)),
    ("categorical", "cycle code 1", set_("Cycle(R/I)", 1)),
    ("categorical", "yes/no = 1.4", set_("hair growth(Y/N)", 1.4)),
    ("categorical", "yes/no = 2", set_("Skin darkening (Y/N)", 2)),
    ("categorical", "yes/no = -1", set_("Weight gain(Y/N)", -1)),
    ("age", "age 15", set_("Age (yrs)", 15)),
    ("age", "age 17.9", set_("Age (yrs)", 17.9)),
    ("age", "age 49", set_("Age (yrs)", 49)),
    ("age", "age 55", set_("Age (yrs)", 55)),
    ("range", "weight 0 kg", set_("Weight (Kg)", 0)),
    ("range", "weight 300 kg", set_("Weight (Kg)", 300)),
    ("range", "BMI 5", set_("BMI", 5)),
    ("range", "BMI 90", set_("BMI", 90)),
    ("range", "negative cycle length", set_("Cycle length(days)", -3)),
    ("range", "cycle length 28 (days between periods)", set_("Cycle length(days)", 28)),
    ("units", "weight in lb sent as kg (143 lb, BMI 24.6)", set_("Weight (Kg)", 143)),
    ("units", "BMI inconsistent with weight (65 kg, BMI 45)", set_("BMI", 45)),
]

# Valid requests that must succeed.
VALID_CASES = [
    ("baseline", VALID),
    ("age 18 (lower bound)", set_("Age (yrs)", 18)),
    ("age 48 (upper bound)", set_("Age (yrs)", 48)),
    ("irregular cycle", set_("Cycle(R/I)", 4)),
    ("all symptoms yes", with_(**{"Cycle(R/I)": 4, "Weight gain(Y/N)": 1, "hair growth(Y/N)": 1,
                                  "Skin darkening (Y/N)": 1, "Hair loss(Y/N)": 1,
                                  "Pimples(Y/N)": 1, "Fast food (Y/N)": 1})),
    ("names with extra spaces", {k.replace(" ", "  "): v for k, v in VALID.items()}),
    ("numbers as strings", {k: str(v) for k, v in VALID.items()}),
]


def post(features):
    # Starlette's JSON encoder rejects NaN/inf, so send them as raw JSON tokens.
    import json
    body = json.dumps({"features": features}, allow_nan=True)
    return client.post("/api/predict", content=body, headers={"Content-Type": "application/json"})


def run():
    rows = []
    for cat, desc, payload in FAULTS:
        r = post(payload)
        rows.append(("reject", cat, desc, r.status_code, r.status_code == 422))
    for desc, payload in VALID_CASES:
        r = post(payload)
        ok = r.status_code == 200 and r.json()["model_version"] == main.VERSION
        rows.append(("accept", "valid", desc, r.status_code, ok))
    # Determinism: the same request twice gives the same probability.
    a = post(VALID).json()["probability"][1]
    b = post(VALID).json()["probability"][1]
    rows.append(("accept", "valid", "deterministic output", 200, math.isclose(a, b)))
    return rows


def test_faults_rejected():
    for cat, desc, payload in FAULTS:
        r = post(payload)
        assert r.status_code == 422, (desc, r.status_code, r.text)


def test_valid_accepted():
    for desc, payload in VALID_CASES:
        r = post(payload)
        assert r.status_code == 200, (desc, r.text)
        body = r.json()
        assert body["threshold_used"] == main.THRESHOLD
        assert body["label"] in ("Elevated Risk", "Lower Risk")


def test_info():
    info = client.get("/api/info").json()
    assert info["features"] == main.FEATURES
    assert info["age_range"] == [18, 48]


if __name__ == "__main__":
    rows = run()
    for kind, cat, desc, code, ok in rows:
        print(f"{'PASS' if ok else 'FAIL'}  {kind:6s} {cat:11s} {code}  {desc}")
    nf = sum(1 for r in rows if r[0] == "reject")
    nv = len(rows) - nf
    print(f"\nrejected {sum(r[4] for r in rows if r[0]=='reject')}/{nf} faulty requests; "
          f"accepted {sum(r[4] for r in rows if r[0]=='accept')}/{nv} valid requests")
    sys.exit(0 if all(r[4] for r in rows) else 1)
