from flask import Flask, jsonify, request
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

app = Flask(__name__)

# Load the diabetes dataset and train the model once when the app starts
X, y = load_diabetes(return_X_y=True)
X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": "linear_regression"})


def _prepare_samples(features):
    if not isinstance(features, list) or not features:
        raise ValueError("Features must be a non-empty list")

    if isinstance(features[0], (int, float)):
        sample = [float(x) for x in features]
        if len(sample) != 10:
            raise ValueError("Expected 10 feature values for one prediction")
        return [sample]

    if isinstance(features[0], list):
        samples = []
        for item in features:
            sample = [float(x) for x in item]
            if len(sample) != 10:
                raise ValueError("Each sample must contain 10 feature values")
            samples.append(sample)
        return samples

    raise ValueError("Invalid features format")


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}

    if "features" not in payload:
        return jsonify({"error": "Please send a JSON body with a 'features' field."}), 400

    try:
        samples = _prepare_samples(payload["features"])
        predictions = [round(float(p), 4) for p in model.predict(samples)]

        if len(predictions) == 1:
            return jsonify({"prediction": predictions[0]})
        return jsonify({"predictions": predictions})
    except Exception as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400


@app.post("/predict/batch")
def predict_batch():
    payload = request.get_json(silent=True) or {}

    if "features" not in payload:
        return jsonify({"error": "Please send a JSON body with a 'features' field."}), 400

    try:
        samples = _prepare_samples(payload["features"])
        predictions = [round(float(p), 4) for p in model.predict(samples)]
        return jsonify({"predictions": predictions})
    except Exception as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
