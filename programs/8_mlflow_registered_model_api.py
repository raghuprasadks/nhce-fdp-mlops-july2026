import os
import mlflow
import mlflow.pyfunc
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)

FEATURES_BY_DATASET = {
    "boston": [
        "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE", "DIS", "RAD", "TAX",
        "PTRATIO", "B", "LSTAT"
    ],
    "california_housing": [
        "MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population",
        "AveOccup", "Latitude", "Longitude"
    ],
}

MODEL = None
MODEL_NAME = None
MODEL_VERSION = None


def resolve_model():
    global MODEL, MODEL_NAME, MODEL_VERSION
    if MODEL is not None:
        return MODEL

    model_name = os.getenv("MODEL_NAME")
    model_version = os.getenv("MODEL_VERSION")

    client = mlflow.MlflowClient()
    if not model_name:
        registered_models = client.search_registered_models()
        for model in registered_models:
            if model.name.endswith("regression-best-model"):
                model_name = model.name
                break

    if not model_name:
        raise RuntimeError("No registered regression model was found in MLflow.")

    if not model_version:
        latest_versions = client.get_latest_versions(model_name)
        if latest_versions:
            model_version = str(latest_versions[0].version)

    MODEL_NAME = model_name
    MODEL_VERSION = model_version

    if model_version:
        model_uri = f"models:/{model_name}/{model_version}"
    else:
        model_uri = f"models:/{model_name}/Production"

    MODEL = mlflow.pyfunc.load_model(model_uri)
    return MODEL


def _prepare_dataframe(payload):
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object.")

    feature_names = payload.get("feature_names")
    if not feature_names:
        if MODEL_NAME and "boston" in MODEL_NAME.lower():
            feature_names = FEATURES_BY_DATASET["boston"]
        else:
            feature_names = FEATURES_BY_DATASET["california_housing"]

    if "features" not in payload:
        raise ValueError("Please send a JSON body with a 'features' field.")

    raw_features = payload["features"]
    if not isinstance(raw_features, list) or not raw_features:
        raise ValueError("Features must be a non-empty list.")

    if isinstance(raw_features[0], (int, float)):
        values = [float(x) for x in raw_features]
        if len(values) != len(feature_names):
            raise ValueError(f"Expected {len(feature_names)} feature values.")
        return pd.DataFrame([values], columns=feature_names)

    if isinstance(raw_features[0], list):
        rows = []
        for row in raw_features:
            values = [float(x) for x in row]
            if len(values) != len(feature_names):
                raise ValueError(f"Each record must contain {len(feature_names)} values.")
            rows.append(values)
        return pd.DataFrame(rows, columns=feature_names)

    raise ValueError("Features must be a list of numbers or a list of lists.")


@app.get("/health")
def health():
    try:
        model = resolve_model()
        return jsonify({
            "status": "ok",
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "model_type": type(model).__name__,
        })
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.post("/predict")
def predict():
    try:
        model = resolve_model()
        df = _prepare_dataframe(request.get_json(silent=True) or {})
        predictions = model.predict(df)
        values = [round(float(p), 4) for p in predictions]
        return jsonify({"predictions": values})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
