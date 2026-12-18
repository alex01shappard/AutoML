from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import logging
import threading
import uuid

import mlflow
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from mlflow.tracking import MlflowClient


# ---------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
LOG_DIR = PROJECT_ROOT / "logs"

MLFLOW_DB = PROJECT_ROOT / "mlflow_registry.db"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"

MODEL_A_NAME = "CreditRiskCatBoost"
MODEL_B_NAME = "CreditRiskPyCaret"

DEFAULT_MODEL_A_PERCENT = 70

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("credit-risk-ab-router")

# Shared state for the Flask process.
traffic_lock = threading.Lock()
log_lock = threading.Lock()
traffic_config = {
    "model_a_percent": DEFAULT_MODEL_A_PERCENT
}


# ---------------------------------------------------------
# Data schema
# ---------------------------------------------------------

def load_feature_schema():
    """Read feature names and categorical columns from training data."""
    train_path = DATA_DIR / "train.csv"

    if not train_path.exists():
        raise FileNotFoundError(f"Training data not found: {train_path}")

    train = pd.read_csv(train_path)

    if "target" not in train.columns:
        raise ValueError("Column 'target' is missing from train.csv")

    feature_columns = [column for column in train.columns if column != "target"]

    categorical_columns = [
        column
        for column in feature_columns
        if (
            pd.api.types.is_object_dtype(train[column].dtype)
            or isinstance(train[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(train[column].dtype)
        )
    ]

    return feature_columns, categorical_columns


FEATURE_COLUMNS, CATEGORICAL_COLUMNS = load_feature_schema()


def prepare_input_features(features):
    """Validate and transform one incoming observation."""
    if not isinstance(features, dict):
        raise ValueError("'features' must be a JSON object")

    missing = [column for column in FEATURE_COLUMNS if column not in features]
    unknown = [column for column in features if column not in FEATURE_COLUMNS]

    if missing:
        raise ValueError(f"Missing required features: {missing}")

    if unknown:
        raise ValueError(f"Unknown features: {unknown}")

    frame = pd.DataFrame(
        [[features[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    for column in CATEGORICAL_COLUMNS:
        frame[column] = (
            frame[column]
            .where(frame[column].notna(), "MISSING")
            .astype(str)
        )

    numeric_columns = [
        column for column in FEATURE_COLUMNS
        if column not in CATEGORICAL_COLUMNS
    ]

    for column in numeric_columns:
        original = frame[column]
        converted = pd.to_numeric(original, errors="coerce")

        invalid = original.notna() & converted.isna()
        if invalid.any():
            raise ValueError(
                f"Feature '{column}' must contain a numeric value"
            )

        frame[column] = converted

    return frame


# ---------------------------------------------------------
# MLflow Model Registry
# ---------------------------------------------------------

def load_registered_model(client, model_name, stage):
    """Load the latest model version assigned to a registry stage."""
    versions = client.get_latest_versions(
        model_name,
        stages=[stage]
    )

    if not versions:
        raise RuntimeError(
            f"No model version found for {model_name} in stage {stage}"
        )

    selected = max(versions, key=lambda item: int(item.version))
    model_uri = f"models:/{model_name}/{selected.version}"

    logger.info(
        "Loading %s version %s from stage %s",
        model_name,
        selected.version,
        stage
    )

    model = mlflow.pyfunc.load_model(model_uri)

    return {
        "name": model_name,
        "version": str(selected.version),
        "stage": stage,
        "model": model
    }


def load_models():
    """Initialize MLflow and load Model A and Model B."""
    if not MLFLOW_DB.exists():
        raise FileNotFoundError(
            f"MLflow Registry database not found: {MLFLOW_DB}"
        )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_registry_uri(MLFLOW_TRACKING_URI)

    client = MlflowClient()

    model_a = load_registered_model(
        client,
        MODEL_A_NAME,
        "Production"
    )

    model_b = load_registered_model(
        client,
        MODEL_B_NAME,
        "Staging"
    )

    return {"A": model_a, "B": model_b}


# ---------------------------------------------------------
# Traffic allocation
# ---------------------------------------------------------

def assign_model(user_id):
    """
    Deterministically assign a user to Model A or Model B.

    The same user_id always receives the same assignment while
    the traffic percentage remains unchanged.
    """
    digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100

    with traffic_lock:
        model_a_percent = traffic_config["model_a_percent"]

    if bucket < model_a_percent:
        return "A", model_a_percent

    return "B", model_a_percent


# ---------------------------------------------------------
# Request logging
# ---------------------------------------------------------

def log_prediction(
    request_id,
    user_id,
    model_info,
    model_group,
    model_a_percent,
    features,
    prediction
):
    """Append request, model version and prediction to a CSV log."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "ab_predictions.csv"

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "user_id": user_id,
        "model_group": model_group,
        "model_name": model_info["name"],
        "model_version": model_info["version"],
        "model_stage": model_info["stage"],
        "model_a_percent": model_a_percent,
        "model_b_percent": 100 - model_a_percent,
        "input_features": json.dumps(features, ensure_ascii=False, default=str),
        "prediction": json.dumps(prediction, ensure_ascii=False, default=str)
    }

    columns = list(record.keys())

    with log_lock:
        file_exists = log_path.exists()

        with open(log_path, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)

            if not file_exists:
                writer.writeheader()

            writer.writerow(record)


# ---------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------

def make_json_safe(value):
    """Convert NumPy and pandas values into JSON-compatible values."""
    if isinstance(value, pd.DataFrame):
        return value.iloc[0].to_dict()

    if isinstance(value, pd.Series):
        return make_json_safe(value.iloc[0])

    if isinstance(value, np.ndarray):
        if value.size == 1:
            return make_json_safe(value.reshape(-1)[0])
        return [make_json_safe(item) for item in value.tolist()]

    if isinstance(value, np.generic):
        return make_json_safe(value.item())

    if value is None or value is pd.NA:
        return None

    if isinstance(value, float) and np.isnan(value):
        return None

    if isinstance(value, dict):
        return {str(key): make_json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]

    if isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


# ---------------------------------------------------------
# Flask application
# ---------------------------------------------------------

def create_app():
    app = Flask(__name__)

    models = load_models()

    @app.get("/")
    def index():
        return jsonify({
            "service": "Credit Risk A/B Router",
            "status": "running",
            "endpoints": {
                "health": "GET /health",
                "predict": "POST /predict",
                "traffic_config": "GET or POST /config/traffic"
            }
        })

    @app.get("/health")
    def health():
        return jsonify({
            "status": "healthy",
            "models": {
                "A": {
                    "name": models["A"]["name"],
                    "version": models["A"]["version"],
                    "stage": models["A"]["stage"]
                },
                "B": {
                    "name": models["B"]["name"],
                    "version": models["B"]["version"],
                    "stage": models["B"]["stage"]
                }
            }
        })

    @app.route("/config/traffic", methods=["GET", "POST"])
    def configure_traffic():
        if request.method == "GET":
            with traffic_lock:
                percentage = traffic_config["model_a_percent"]

            return jsonify({
                "model_a_percent": percentage,
                "model_b_percent": 100 - percentage
            })

        payload = request.get_json(silent=True) or {}
        percentage = payload.get("model_a_percent")

        if (
            isinstance(percentage, bool)
            or not isinstance(percentage, (int, float))
            or not 0 <= percentage <= 100
        ):
            return jsonify({
                "error": "model_a_percent must be a number between 0 and 100"
            }), 400

        with traffic_lock:
            traffic_config["model_a_percent"] = float(percentage)

        return jsonify({
            "message": "Traffic allocation updated",
            "model_a_percent": float(percentage),
            "model_b_percent": 100 - float(percentage)
        })

    @app.post("/predict")
    def predict():
        payload = request.get_json(silent=True)

        if not isinstance(payload, dict):
            return jsonify({
                "error": "Request body must be a JSON object"
            }), 400

        user_id = payload.get("user_id")
        if not isinstance(user_id, str) or not user_id.strip():
            return jsonify({
                "error": "'user_id' is required and must be a non-empty string"
            }), 400

        try:
            features = payload.get("features")
            input_frame = prepare_input_features(features)
        except ValueError as error:
            return jsonify({"error": str(error)}), 400

        request_id = str(uuid.uuid4())

        model_group, model_a_percent = assign_model(user_id.strip())
        model_info = models[model_group]

        try:
            raw_prediction = model_info["model"].predict(input_frame)
            prediction = make_json_safe(raw_prediction)

            log_prediction(
                request_id=request_id,
                user_id=user_id,
                model_info=model_info,
                model_group=model_group,
                model_a_percent=model_a_percent,
                features=features,
                prediction=prediction
            )

        except Exception as error:
            logger.exception("Prediction failed")
            return jsonify({
                "error": "Model prediction failed",
                "details": str(error),
                "request_id": request_id
            }), 500

        return jsonify({
            "request_id": request_id,
            "user_id": user_id,
            "assigned_model": model_group,
            "model_name": model_info["name"],
            "model_version": model_info["version"],
            "model_stage": model_info["stage"],
            "traffic_split": {
                "model_a_percent": model_a_percent,
                "model_b_percent": 100 - model_a_percent
            },
            "prediction": prediction
        })

    return app


if __name__ == "__main__":
    application = create_app()

    print("=" * 60)
    print("CREDIT RISK A/B ROUTER")
    print("=" * 60)
    print("Model A: CatBoost / Production")
    print("Model B: PyCaret candidate / Staging")
    print("Default traffic split: 70% / 30%")
    print("Server: http://127.0.0.1:5000")

    application.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )
