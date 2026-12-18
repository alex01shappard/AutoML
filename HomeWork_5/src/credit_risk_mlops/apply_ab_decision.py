from pathlib import Path
from datetime import datetime, timezone
import json

import mlflow
from mlflow.tracking import MlflowClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "reports"

MLFLOW_DB = PROJECT_ROOT / "mlflow_registry.db"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"

MODEL_A_NAME = "CreditRiskCatBoost"
MODEL_B_NAME = "CreditRiskPyCaret"


def get_latest_version(client, model_name):
    """Return the latest registered version of a model."""
    versions = client.search_model_versions(
        f"name='{model_name}'"
    )

    if not versions:
        raise RuntimeError(
            f"No registered versions found for {model_name}"
        )

    return max(versions, key=lambda item: int(item.version))


def set_model_stage(client, model_name, stage):
    """Move the latest model version to the requested registry stage."""
    version = get_latest_version(client, model_name)

    if version.current_stage != stage:
        client.transition_model_version_stage(
            name=model_name,
            version=version.version,
            stage=stage,
            archive_existing_versions=(stage in ["Production", "Staging"])
        )

    updated = client.get_model_version(
        name=model_name,
        version=version.version
    )

    print(
        f"{model_name}: version {updated.version} "
        f"-> {updated.current_stage}"
    )

    return {
        "model_name": model_name,
        "version": str(updated.version),
        "stage": updated.current_stage
    }


def main():
    report_path = REPORT_DIR / "ab_test_report.json"

    if not report_path.exists():
        raise FileNotFoundError(
            f"A/B report not found: {report_path}"
        )

    if not MLFLOW_DB.exists():
        raise FileNotFoundError(
            f"MLflow Registry database not found: {MLFLOW_DB}"
        )

    with open(report_path, "r", encoding="utf-8") as file:
        report = json.load(file)

    decision = report.get("decision")

    print("=" * 60)
    print("APPLY A/B DECISION TO MLFLOW MODEL REGISTRY")
    print("=" * 60)
    print("A/B decision:", decision)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_registry_uri(MLFLOW_TRACKING_URI)

    client = MlflowClient()

    if decision == "KEEP_MODEL_A_IN_PRODUCTION":
        print("\nKeeping Model A in Production.")
        result_a = set_model_stage(
            client, MODEL_A_NAME, "Production"
        )
        result_b = set_model_stage(
            client, MODEL_B_NAME, "Staging"
        )

    elif decision == "PROMOTE_MODEL_B_TO_PRODUCTION":
        print("\nPromoting Model B to Production.")
        result_a = set_model_stage(
            client, MODEL_A_NAME, "Archived"
        )
        result_b = set_model_stage(
            client, MODEL_B_NAME, "Production"
        )

    else:
        raise ValueError(
            f"Unknown A/B decision in report: {decision}"
        )

    result = {
        "applied_at": datetime.now(timezone.utc).isoformat(),
        "decision": decision,
        "models": {
            "A": result_a,
            "B": result_b
        }
    }

    output_path = REPORT_DIR / "mlflow_promotion_report.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False)

    print("\nRegistry decision report saved:", output_path)
    print("\nRegistry stages synchronized successfully.")


if __name__ == "__main__":
    main()
