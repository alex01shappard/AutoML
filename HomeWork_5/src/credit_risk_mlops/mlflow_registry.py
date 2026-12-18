from pathlib import Path
import json
import time

import mlflow
from mlflow.tracking import MlflowClient
from catboost import CatBoostClassifier
from pycaret.classification import load_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

# Отдельная локальная база MLflow для Model Registry
MLFLOW_DB = PROJECT_ROOT / "mlflow_registry.db"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"

CATBOOST_MODEL_NAME = "CreditRiskCatBoost"
PYCARET_MODEL_NAME = "CreditRiskPyCaret"


def setup_mlflow():
    """Configure MLflow Tracking and Model Registry."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_registry_uri(MLFLOW_TRACKING_URI)

    client = MlflowClient()

    print("MLflow Tracking URI:", MLFLOW_TRACKING_URI)
    print("MLflow Registry initialized.")

    return client


def register_model(model_uri, model_name, stage, description):
    """Register a model and assign the requested registry stage."""
    client = MlflowClient()

    print(f"\nRegistering model: {model_name}")

    # Create a registered model if it does not exist.
    try:
        client.get_registered_model(model_name)
    except Exception:
        client.create_registered_model(
            model_name,
            description=description
        )

    # Register a new model version.
    registered = mlflow.register_model(
        model_uri=model_uri,
        name=model_name
    )

    version = registered.version

    # Wait until registration is ready.
    for _ in range(30):
        model_version = client.get_model_version(
            name=model_name,
            version=version
        )

        if model_version.status == "READY":
            break

        if model_version.status == "FAILED_REGISTRATION":
            raise RuntimeError(
                f"Registration failed: {model_name}, version {version}"
            )

        time.sleep(1)

    # Archive any previous version in the target stage.
    previous_versions = client.get_latest_versions(
        model_name,
        stages=[stage]
    )

    for previous in previous_versions:
        if previous.version != version:
            client.transition_model_version_stage(
                name=model_name,
                version=previous.version,
                stage="Archived"
            )

    # Assign the new stage.
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage
    )

    client.set_model_version_tag(
        name=model_name,
        version=version,
        key="assignment",
        value="HomeWork_5"
    )

    print(f"Registered: {model_name}")
    print(f"Version: {version}")
    print(f"Stage: {stage}")

    return version


def register_catboost(client):
    """Register CatBoost baseline as Production."""
    model_path = MODEL_DIR / "catboost_baseline.cbm"

    if not model_path.exists():
        raise FileNotFoundError(
            f"CatBoost model not found: {model_path}"
        )

    model = CatBoostClassifier()
    model.load_model(str(model_path))

    with mlflow.start_run(run_name="register_catboost_baseline") as run:
        mlflow.log_param("model_type", "CatBoost")
        mlflow.log_param("role", "Model A - baseline")

        model_info = mlflow.catboost.log_model(
            cb_model=model,
            artifact_path="model"
        )

        model_uri = model_info.model_uri

    version = register_model(
        model_uri=model_uri,
        model_name=CATBOOST_MODEL_NAME,
        stage="Production",
        description="CatBoost baseline credit risk classifier"
    )

    return version


def register_pycaret(client):
    """Register PyCaret-selected model as Staging."""
    model_path = MODEL_DIR / "pycaret_candidate"

    if not (MODEL_DIR / "pycaret_candidate.pkl").exists():
        raise FileNotFoundError(
            f"PyCaret model not found: {MODEL_DIR / 'pycaret_candidate.pkl'}"
        )

    model = load_model(str(model_path))

    with mlflow.start_run(run_name="register_pycaret_candidate") as run:
        mlflow.log_param("model_type", "PyCaret AutoML")
        mlflow.log_param("selected_algorithm", "LightGBM")
        mlflow.log_param("role", "Model B - candidate")

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model"
        )

        model_uri = model_info.model_uri

    version = register_model(
        model_uri=model_uri,
        model_name=PYCARET_MODEL_NAME,
        stage="Staging",
        description="Best model selected by PyCaret AutoML"
    )

    return version


def show_registry(client):
    """Print registered models and their versions."""
    print("\n========== MLflow MODEL REGISTRY ==========")

    for model_name in [CATBOOST_MODEL_NAME, PYCARET_MODEL_NAME]:
        print(f"\nModel: {model_name}")

        try:
            versions = client.search_model_versions(
                f"name='{model_name}'"
            )

            for version in versions:
                print(
                    f"  Version: {version.version} | "
                    f"Stage: {version.current_stage} | "
                    f"Status: {version.status}"
                )

        except Exception as error:
            print("Could not read model versions:", error)


def main():
    print("=" * 60)
    print("MLFLOW MODEL REGISTRY")
    print("=" * 60)

    client = setup_mlflow()

    catboost_version = register_catboost(client)
    pycaret_version = register_pycaret(client)

    show_registry(client)

    result = {
        "tracking_uri": MLFLOW_TRACKING_URI,
        "models": {
            CATBOOST_MODEL_NAME: {
                "version": catboost_version,
                "stage": "Production"
            },
            PYCARET_MODEL_NAME: {
                "version": pycaret_version,
                "stage": "Staging"
            }
        }
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "mlflow_registry_report.json"
    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False)

    print("\nRegistry report saved:", report_path)
    print("\nMLflow Model Registry completed successfully.")


if __name__ == "__main__":
    main()
