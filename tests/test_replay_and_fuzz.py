"""
Two checks of the Obyrin API that do not depend on a hand-written fault list.

1. Replay (false rejections): every record of the training dataset is turned into
   the request the web client would send for that woman -- weight converted to
   whole pounds and back, height to feet/inches and back, BMI recomputed the way
   the client computes it -- and posted to the API. A validator that rejects real
   answers is a failure too.

2. Property-based fuzzing (Hypothesis): requests are generated from a grammar of
   arbitrary JSON values per feature (any float including NaN/inf, any integer,
   text, null, booleans, lists, dicts) plus random missing and extra keys. The
   oracle is the model's *training support*, taken from the data, not from the
   validator's code:
     - categorical answers must be one of the values seen in training,
     - numeric answers must lie within the training minimum..maximum,
     - age must be 18-48.
   For each request we record whether the API accepted it and whether it lay
   inside that support. Properties checked: no request ever causes a server
   error (5xx); every accepted response is well formed; every accepted request
   outside the training range is flagged in `outside_training_range` (and was
   clipped before scoring). Agreement between "accepted" and "inside support"
   is reported, not asserted.

Usage (repository root):
    python tests/test_replay_and_fuzz.py path/to/PCOS_data.csv [n_fuzz]
"""

import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.chdir(os.path.join(os.path.dirname(__file__), ".."))

from fastapi.testclient import TestClient  # noqa: E402
from hypothesis import HealthCheck, given, settings, strategies as st  # noqa: E402

import main  # noqa: E402

client = TestClient(main.app)
FEATS = main.FEATURES
BINARY = [f for f in FEATS if main.DOMAINS[f]["type"] == "categorical" and f != "Cycle(R/I)"]


def post(features):
    body = json.dumps({"features": features}, allow_nan=True)
    return client.post("/api/predict", content=body, headers={"Content-Type": "application/json"})


def norm(c):
    return " ".join(str(c).split())


# ---------------------------------------------------------------- 1. replay
def client_request(row):
    """Reproduce templates/index.html: lbs entered as a whole number, ft/in, BMI recomputed."""
    lbs = round(row["Weight (Kg)"] * 2.2046)
    total_in = round(row["Height(Cm)"] / 2.54)
    ft, inch = divmod(total_in, 12)
    kg = round(lbs / 2.2046, 1)
    cm = round(ft * 30.48 + inch * 2.54, 1)
    bmi = round(kg / (cm / 100) ** 2, 1)
    cyc = 4 if row["Cycle(R/I)"] in (4, 5) else 2          # the client offers only Regular (2) / Irregular (4)
    clen = int(min(12, max(1, row["Cycle length(days)"])))  # the client's input allows 1-12
    req = {"Age (yrs)": int(row["Age (yrs)"]), "Weight (Kg)": kg, "BMI": bmi, "Cycle(R/I)": cyc,
           "Cycle length(days)": clen}
    for b in BINARY:
        req[b] = int(row[b]) if not pd.isna(row[b]) else 0
    clamped = clen != row["Cycle length(days)"]
    return req, clamped


def replay(path):
    df = pd.read_csv(path)
    df.columns = [norm(c) for c in df.columns]
    for c in ["Age (yrs)", "Weight (Kg)", "Height(Cm)", "Cycle(R/I)", "Cycle length(days)"] + BINARY:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    rejected, clamped, reasons = 0, 0, {}
    for _, row in df.iterrows():
        req, cl = client_request(row)
        clamped += cl
        r = post(req)
        if r.status_code != 200:
            rejected += 1
            k = r.json()["detail"]["error"]
            reasons[k] = reasons.get(k, 0) + 1
    return len(df), rejected, clamped, reasons


# ---------------------------------------------------------------- 2. fuzzing
def training_support(path):
    df = pd.read_csv(path)
    df.columns = [norm(c) for c in df.columns]
    sup = {}
    for f in FEATS:
        v = pd.to_numeric(df[f], errors="coerce").dropna()
        if f == "Cycle(R/I)":
            sup[f] = ("set", {2.0, 4.0})
        elif f in BINARY:
            sup[f] = ("set", {0.0, 1.0})
        elif f == "Age (yrs)":
            sup[f] = ("range", 18.0, 48.0)
        else:
            sup[f] = ("range", float(v.min()), float(v.max()))
    return sup


def in_support(req, sup):
    if set(req) != set(FEATS):
        return False
    for f, v in req.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return False
        s = sup[f]
        if s[0] == "set" and float(v) not in s[1]:
            return False
        if s[0] == "range" and not s[1] <= v <= s[2]:
            return False
    return True


any_value = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True, width=64),
    st.integers(min_value=-10**6, max_value=10**6),
    st.sampled_from([0, 1, 2, 3, 4, 5, 0.5, 1.4, -1]),
    st.text(max_size=6), st.none(), st.booleans(),
    st.lists(st.integers(0, 3), max_size=2), st.dictionaries(st.text(max_size=3), st.integers(), max_size=1),
)


def plausible_value(f, sup):
    s = sup[f]
    if s[0] == "set":
        return st.sampled_from(sorted(s[1]))
    lo, hi = s[1], s[2]
    pad = 0.5 * (hi - lo)
    return st.floats(min_value=lo - pad, max_value=hi + pad, allow_nan=False, allow_infinity=False)


def request_strategy(sup):
    """A plausible answer set, then 0-2 features corrupted, and sometimes a key dropped or added."""
    @st.composite
    def make(draw):
        req = {f: draw(plausible_value(f, sup)) for f in FEATS}
        # keep weight and BMI consistent with a height drawn from the adult range most of the time
        if draw(st.booleans()) or draw(st.booleans()):
            h = draw(st.floats(min_value=1.40, max_value=1.85))
            req["BMI"] = round(req["Weight (Kg)"] / h ** 2, 1)
        for f in draw(st.lists(st.sampled_from(FEATS), max_size=2, unique=True)):
            req[f] = draw(any_value)
        if draw(st.integers(0, 9)) == 0:
            req.pop(draw(st.sampled_from(FEATS)), None)
        if draw(st.integers(0, 9)) == 0:
            req[draw(st.sampled_from(["Height(Cm)", "AMH(ng/mL)", "Waist(inch)", "foo"]))] = draw(any_value)
        return req
    return make()


def fuzz(path, n):
    sup = training_support(path)
    tally = {"n": 0, "server_errors": 0, "acc_in": 0, "acc_out": 0, "rej_in": 0, "rej_out": 0, "bad_body": 0,
             "acc_out_unflagged": 0}
    acc_out_examples = []
    rej_in_reasons = {}

    @settings(max_examples=n, deadline=None, derandomize=True, database=None,
              suppress_health_check=list(HealthCheck))
    @given(request_strategy(sup))
    def run(req):
        r = post(req)
        tally["n"] += 1
        if r.status_code >= 500:
            tally["server_errors"] += 1
            return
        ok = r.status_code == 200
        ins = in_support(req, sup)
        if ok:
            b = r.json()
            p = b["probability"][1]
            if not (0 <= p <= 1 and b["prediction"] == int(p >= b["threshold_used"])):
                tally["bad_body"] += 1
            if not ins and not b.get("outside_training_range"):
                tally["acc_out_unflagged"] += 1
        key = ("acc_" if ok else "rej_") + ("in" if ins else "out")
        tally[key] += 1
        if key == "rej_in":
            why = r.json()["detail"]["error"].split(" (")[0]
            rej_in_reasons[why] = rej_in_reasons.get(why, 0) + 1
        if key == "acc_out" and len(acc_out_examples) < 5:
            acc_out_examples.append({k: v for k, v in req.items()
                                     if not (sup[k][0] == "set" and v in sup[k][1])})
    run()
    return tally, acc_out_examples, sup, rej_in_reasons


if __name__ == "__main__":
    data = sys.argv[1] if len(sys.argv) > 1 else "PCOS_data.csv"
    n_fuzz = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
    n, rej, cl, why = replay(data)
    print(f"REPLAY: {n} dataset records sent as the client would send them; rejected {rej}"
          f" ({cl} had cycle length clamped to the client's 1-12 range). Reasons: {why}")
    t, ex, sup, rr = fuzz(data, n_fuzz)
    print("FUZZ:", t)
    print("rejected though inside training support, by reason:", rr)
    print("training support:", {k: v for k, v in sup.items() if v[0] == 'range'})
    print("accepted though outside training support (examples):", ex)
    sys.exit(0 if (t["server_errors"] == 0 and t["bad_body"] == 0 and t["acc_out_unflagged"] == 0) else 1)
