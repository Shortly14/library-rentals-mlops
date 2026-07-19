"""
app.py — Library Rentals demand prediction API.

The model (models/model.pkl) and scaler (models/scaler.pkl) were trained on 43
engineered features (see notebooks/02_library_rentals_full_pipeline.ipynb), not the
3 raw fields the original app.py stub sent. preprocessing.FeatureBuilder rebuilds
that full pipeline so /predict can accept simple, human-friendly JSON and still
produce a feature vector the model actually recognizes.
"""

import logging

import joblib
from flask import Flask, jsonify, request

from preprocessing import FeatureBuilder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

MODEL_PATH = "models/model.pkl"
SCALER_PATH = "models/scaler.pkl"
DATA_PATH = "data/hail_library_rentals.csv"

logger.info("Loading model from %s ...", MODEL_PATH)
model = joblib.load(MODEL_PATH)
logger.info("Loading scaler from %s ...", SCALER_PATH)
scaler = joblib.load(SCALER_PATH)

FEATURE_ORDER = list(getattr(scaler, "feature_names_in_", []))

logger.info("Rebuilding feature-engineering lookups from %s ...", DATA_PATH)
feature_builder = FeatureBuilder(data_path=DATA_PATH, feature_order=FEATURE_ORDER or None)
logger.info("Ready. Expecting %d input features.", len(FEATURE_ORDER))

REQUIRED_FIELDS = ["Hour", "Temperature_C", "Humidity_pct"]


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "n_features": len(FEATURE_ORDER)})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Request body must be JSON."}), 400

    missing = [f for f in REQUIRED_FIELDS if f not in data]
    if missing:
        return jsonify({"error": f"Missing required field(s): {', '.join(missing)}"}), 400

    try:
        row_df = feature_builder.build_row(data)
        features_scaled = scaler.transform(row_df)
        prediction = model.predict(features_scaled, verbose=0)
        predicted_value = float(prediction[0][0] if hasattr(prediction[0], "__len__") else prediction[0])
    except Exception as exc:  # noqa: BLE001 - surface a clean 400 instead of a stack trace
        logger.exception("Prediction failed")
        return jsonify({"error": f"Could not generate a prediction: {exc}"}), 400

    return jsonify({"predicted_rentals": max(0.0, round(predicted_value, 2))})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
