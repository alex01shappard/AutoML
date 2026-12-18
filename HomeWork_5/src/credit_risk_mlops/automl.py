
from pathlib import Path
import json

import pandas as pd

from pycaret.classification import (
    setup,
    compare_models,
    finalize_model,
    save_model,
    predict_model,
    pull,
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


# ============================================================
# PATHS AND SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

TARGET = "target"
RANDOM_STATE = 42


# ============================================================
# MAIN AUTOML PIPELINE
# ============================================================

def train_automl():
    """
    Train Model B using PyCaret AutoML.

    Model selection:
        - PyCaret compare_models()
        - Stratified 5-fold cross-validation
        - F1-score as the selection metric

    Training:
        - Uses train.csv only
        - Does not use test.csv during model selection

    Evaluation:
        - Uses independent test.csv
    """

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not test_path.exists():
        raise FileNotFoundError(test_path)

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    if TARGET not in train.columns or TARGET not in test.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")

    feature_columns = [
        column for column in train.columns
        if column != TARGET
    ]

    if set(feature_columns) != set(
        column for column in test.columns if column != TARGET
    ):
        raise ValueError("Train and Test features do not match.")

    # Preserve the feature order from training data.
    test = test[feature_columns + [TARGET]]

    print("=" * 60)
    print("PYCARET AUTOML: MODEL B")
    print("=" * 60)

    print("\nTraining data:", train.shape)
    print("Test data:", test.shape)

    # --------------------------------------------------------
    # PYCARET SETUP
    # --------------------------------------------------------

    print("\nInitializing PyCaret...")

    setup(
        data=train,
        target=TARGET,
        session_id=RANDOM_STATE,
        train_size=0.8,
        fold_strategy="stratifiedkfold",
        fold=5,
        fold_shuffle=True,
        data_split_stratify=True,
        log_experiment=True,
        experiment_name="credit_risk_automl",
        html=False,
        verbose=True,
        n_jobs=-1,
    )

    # --------------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------------

    print("\nComparing models using 5-fold cross-validation...")

    best_model = compare_models(
        sort="F1",
        n_select=1,
        errors="ignore",
    )

    if best_model is None:
        raise RuntimeError("PyCaret did not select a model.")

    # Save the complete comparison leaderboard.
    leaderboard = pull()

    leaderboard_path = REPORTS_DIR / "automl_leaderboard.csv"
    leaderboard.to_csv(leaderboard_path, index=False)

    print("\n========== AUTOML LEADERBOARD ==========")
    print(leaderboard)

    print("\nSelected model:")
    print(best_model)

    # --------------------------------------------------------
    # FINALIZE MODEL
    # --------------------------------------------------------

    print("\nFinalizing selected model...")

    final_model = finalize_model(best_model)

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    model_name = "pycaret_candidate"
    model_path = MODELS_DIR / model_name

    saved_model, saved_model_path = save_model(
        final_model,
        str(model_path),
        verbose=True,
    )

    # --------------------------------------------------------
    # INDEPENDENT TEST EVALUATION
    # --------------------------------------------------------

    print("\nEvaluating Model B on independent test data...")

    predictions_df = predict_model(
        final_model,
        data=test,
        raw_score=True,
        verbose=False,
    )

    if "prediction_label" not in predictions_df.columns:
        raise RuntimeError(
            "PyCaret output does not contain prediction_label."
        )

    y_true = test[TARGET].astype(int).reset_index(drop=True)

    y_pred = (
        predictions_df["prediction_label"]
        .astype(int)
        .reset_index(drop=True)
    )

    # Extract probability of positive class (target = 1).
    probability_column = next(
        (
            column
            for column in predictions_df.columns
            if str(column).lower() == "prediction_score_1"
        ),
        None,
    )

    if probability_column is not None:
        probabilities = predictions_df[
            probability_column
        ].astype(float).reset_index(drop=True)

    else:
        # Fallback: obtain probabilities directly from the
        # finalized PyCaret pipeline.
        if not hasattr(final_model, "predict_proba"):
            raise RuntimeError(
                "Selected model does not support predict_proba."
            )

        probabilities_all = final_model.predict_proba(
            test[feature_columns]
        )

        classes = list(final_model.classes_)

        if 1 not in classes:
            raise RuntimeError(
                "Positive class 1 not found in model classes."
            )

        positive_index = classes.index(1)
        probabilities = pd.Series(
            probabilities_all[:, positive_index]
        )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    metrics = {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        ).tolist(),
    }

    print("\n========== MODEL B TEST METRICS ==========")

    for metric, value in metrics.items():
        print(f"{metric}: {value}")

    # --------------------------------------------------------
    # SAVE PREDICTIONS
    # --------------------------------------------------------

    test_predictions = pd.DataFrame({
        "y_true": y_true,
        "prediction": y_pred,
        "probability": probabilities,
    })

    predictions_path = (
        REPORTS_DIR / "pycaret_candidate_test_predictions.csv"
    )

    test_predictions.to_csv(
        predictions_path,
        index=False,
    )

    # --------------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------------

    metrics_path = (
        REPORTS_DIR / "pycaret_candidate_metrics.json"
    )

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # SAVE METADATA
    # --------------------------------------------------------

    metadata = {
        "model_name": model_name,
        "model_type": best_model.__class__.__name__,
        "automl_framework": "PyCaret",
        "selection_metric": "F1",
        "cross_validation": {
            "strategy": "StratifiedKFold",
            "folds": 5,
            "shuffle": True,
        },
        "training_rows": len(train),
        "test_rows": len(test),
        "features": feature_columns,
        "random_state": RANDOM_STATE,
        "model_artifact": str(saved_model_path),
        "leaderboard": str(leaderboard_path),
        "metrics": metrics,
    }

    metadata_path = (
        MODELS_DIR / "pycaret_candidate_metadata.json"
    )

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n========== SAVED ARTIFACTS ==========")
    print("Model:", saved_model_path)
    print("Metadata:", metadata_path)
    print("Metrics:", metrics_path)
    print("Predictions:", predictions_path)
    print("Leaderboard:", leaderboard_path)

    print("\nPyCaret AutoML completed successfully.")

    return final_model, metrics


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    train_automl()
