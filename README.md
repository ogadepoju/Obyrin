# Obyrin

Free, private PCOS risk screening for non-clinical users. Live at https://obyrin.onrender.com

## How it works
- `templates/index.html`: 11-question questionnaire. It asks the server which features the model needs (`/api/info`) and sends exactly those.
- `main.py`: stateless FastAPI service. Loads `model_bundle.pkl` once, validates each request against the bundle's feature schema and training ranges, returns Elevated / Lower Risk. Nothing is stored or logged.
- `model_bundle.pkl`: imputer, scaler, Logistic Regression, threshold (0.45), feature schema, version.

## Retraining (local only)
    pip install -r requirements-train.txt
    python train.py PCOS_data.csv --out .
Then commit the new `model_bundle.pkl`. The bundle must be loaded with the same scikit-learn version it was trained with (pinned in both requirements files).

Obyrin is a personal awareness tool, not a diagnosis.
