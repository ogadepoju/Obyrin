# Obyrin

Free risk screening for PMOS (polyendocrine metabolic ovarian syndrome, formerly PCOS) for women aged 18–48, from 11 questions anyone can answer at home. Live at https://obyrin.onrender.com

## How it works
- `templates/index.html`: the questionnaire. It asks the server which features the model needs (`/api/info`) and sends exactly those. Ages outside 18–48 are stopped before any request.
- `main.py`: stateless FastAPI service. Loads `model_bundle.pkl` once and validates every request against the bundle's input domains (exact names, exact yes/no and cycle codes, age 18–48, plausible weight/BMI/cycle length, weight–BMI consistency). Values beyond the training range are clipped before scoring and flagged in the response. Returns Elevated / Lower Risk. Answers are not stored; the hosting platform keeps standard access logs (time, IP, path).
- `model_bundle.pkl`: imputer, scaler, Logistic Regression, threshold (0.25, set for sensitivity ≥ 0.85), input domains, version (date-datahash-codehash).

## Tests
    pip install -r requirements.txt httpx pytest
    python tests/test_api.py                               # fault-injection suite (30 faulty, 8 valid requests)
    python tests/test_replay_and_fuzz.py PCOS_data.csv 5000  # replay of all dataset records + Hypothesis fuzzing (needs hypothesis)

## Retraining (local only)
    pip install -r requirements-train.txt
    python train_ichi.py PCOS_data.csv --out run --git-sha $(git rev-parse HEAD)
Copy `run/model_bundle.pkl` to the repo root and commit it. The bundle must be loaded with the same scikit-learn version it was trained with (pinned in both requirements files).

Obyrin is a personal awareness tool, not a diagnosis.
