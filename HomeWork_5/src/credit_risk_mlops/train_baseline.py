
from pathlib import Path
import json

import pandas as pd

from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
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
# LOAD DATA
# ============================================================

def load_datasets():
    """Load train, reference and test datasets."""

    train_path = DATA_DIR / "train.csv"
    reference_path = DATA_DIR / "reference.csv"
    test_path = DATA_DIR / "test.csv"

    for path in [train_path, reference_path, test_path]:
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

    train = pd.read_csv(train_path)
    reference = pd.read_csv(reference_path)
    test = pd.read_csv(test_path)

    for name, dataset in [
        ("train", train),
        ("reference", reference),
        ("test", test),
    ]:
        if TARGET not in dataset.columns:
            raise ValueError(f"Column '{TARGET}' is missing in {name}.")

    return train, reference, test


# ============================================================
# FEATURE PREPARATION
# ============================================================

def prepare_features(train, validation, test):
    """Prepare features and categorical columns consistently."""

    feature_columns = [
        column for column in train.columns
        if column != TARGET
    ]

    expected_columns = set(train.columns)

    for name, dataset in [
        ("validation", validation),
        ("test", test),
    ]:
        if set(dataset.columns) != expected_columns:
            raise ValueError(
                f"Columns in {name} do not match training data."
            )

    categorical_columns = train[feature_columns].select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    datasets = {
        "train": train.copy(),
        "validation": validation.copy(),
        "test": test.copy(),
    }

    for dataset in datasets.values():
        for column in categorical_columns:
            dataset[column] = (
                dataset[column]
                .astype("object")
                .fillna("MISSING")
                .astype(str)
            )

    prepared = {}

    for name, dataset in datasets.items():
        X = dataset[feature_columns]
        y = dataset[TARGET].astype(int)

        prepared[name] = (X, y)

    return prepared, feature_columns, categorical_columns


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, predictions, probabilities):
    """Calculate classification metrics."""

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).tolist(),
    }


# ============================================================
# MODEL TRAINING
# ============================================================

def train_model(model_name, include_current=False):
    """
    Train CatBoost model.

    Baseline:
        Train = train.csv
        Validation = reference.csv
        Test = test.csv

    Retrained:
        Train = 80% of train.csv + current.csv
        Validation = 20% of original train.csv
        Test = test.csv
    """

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"TRAINING MODEL: {model_name}")
    print("=" * 60)

    train, reference, test = load_datasets()

    print("\nOriginal dataset sizes:")
    print("Train:", train.shape)
    print("Reference:", reference.shape)
    print("Test:", test.shape)

    # --------------------------------------------------------
    # BASELINE OR RETRAINED DATA SPLIT
    # --------------------------------------------------------

    if include_current:
        current_path = DATA_DIR / "current.csv"

        if not current_path.exists():
            raise FileNotFoundError(
                f"Current dataset not found: {current_path}"
            )

        current = pd.read_csv(current_path)

        if set(current.columns) != set(train.columns):
            raise ValueError(
                "Columns in Current do not match Train."
            )

        current = current[train.columns]

        if current[TARGET].isna().any():
            raise ValueError(
                "Current contains missing target values. "
                "Supervised retraining requires labeled data."
            )

        # Split original Train BEFORE adding Current.
        # Reference is not used for retraining validation,
        # because Current was generated from Reference.
        train_part, validation = train_test_split(
            train,
            test_size=0.2,
            stratify=train[TARGET],
            random_state=RANDOM_STATE,
        )

        # Retrained model learns from train_part + current.
        train = pd.concat(
            [train_part, current],
            ignore_index=True,
        )

        validation_source = "20% holdout from original train"
        training_source = "80% of train + current"

        print("\nCurrent added to training data.")
        print("Original Train portion:", train_part.shape)
        print("Current:", current.shape)
        print("Combined Train:", train.shape)
        print("Validation:", validation.shape)

    else:
        # Baseline uses the original reference dataset
        # for early stopping.
        validation = reference

        validation_source = "reference"
        training_source = "train"

    # --------------------------------------------------------
    # PREPARE FEATURES
    # --------------------------------------------------------

    datasets, feature_columns, categorical_columns = prepare_features(
        train,
        validation,
        test,
    )

    X_train, y_train = datasets["train"]
    X_validation, y_validation = datasets["validation"]
    X_test, y_test = datasets["test"]

    print("\nDataset sizes after preparation:")
    print("Train:", X_train.shape)
    print("Validation:", X_validation.shape)
    print("Test:", X_test.shape)

    print("\nCategorical features:")
    print(categorical_columns)

    # --------------------------------------------------------
    # TRAIN CATBOOST
    # --------------------------------------------------------

    model = CatBoostClassifier(
        iterations=600,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric="F1",
        random_seed=RANDOM_STATE,
        verbose=100,
        allow_writing_files=False,
    )

    print("\nStarting CatBoost training...")

    model.fit(
        X_train,
        y_train,
        cat_features=categorical_columns,
        eval_set=(X_validation, y_validation),
        early_stopping_rounds=60,
        verbose=100,
    )

    print("\nTraining completed.")

    # --------------------------------------------------------
    # EVALUATE ON INDEPENDENT TEST DATA
    # --------------------------------------------------------

    predictions = (
        model.predict(X_test)
        .astype(int)
        .reshape(-1)
    )

    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = calculate_metrics(
        y_test,
        predictions,
        probabilities,
    )

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["good", "bad"],
        zero_division=0,
    )

    print("\n========== TEST METRICS ==========")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")

    print("\nConfusion Matrix:")
    print(metrics["confusion_matrix"])

    print("\nClassification Report:")
    print(report)

    # --------------------------------------------------------
    # OUTPUT FILE NAMES
    # --------------------------------------------------------

    model_path = MODELS_DIR / f"{model_name}.cbm"

    if include_current:
        metadata_path = (
            MODELS_DIR / f"{model_name}_metadata.json"
        )
        metrics_path = REPORTS_DIR / "retrained_metrics.json"
        predictions_path = (
            REPORTS_DIR / "retrained_test_predictions.csv"
        )
    else:
        # Preserve the original baseline metadata filename.
        metadata_path = MODELS_DIR / "model_metadata.json"
        metrics_path = REPORTS_DIR / "baseline_metrics.json"
        predictions_path = (
            REPORTS_DIR / "baseline_test_predictions.csv"
        )

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    model.save_model(str(model_path))

    # --------------------------------------------------------
    # SAVE METADATA
    # --------------------------------------------------------

    metadata = {
        "model_name": model_name,
        "model_type": "CatBoostClassifier",
        "training_source": training_source,
        "validation_source": validation_source,
        "training_rows": int(len(X_train)),
        "validation_rows": int(len(X_validation)),
        "test_rows": int(len(X_test)),
        "features": feature_columns,
        "categorical_features": categorical_columns,
        "included_current_data": bool(include_current),
        "random_state": RANDOM_STATE,
        "best_iteration": int(model.get_best_iteration()),
        "metrics": metrics,
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------------

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # SAVE TEST PREDICTIONS
    # --------------------------------------------------------

    predictions_df = pd.DataFrame({
        "y_true": y_test.reset_index(drop=True),
        "prediction": predictions,
        "probability": probabilities,
    })

    predictions_df.to_csv(
        predictions_path,
        index=False,
    )

    # --------------------------------------------------------
    # FINAL OUTPUT
    # --------------------------------------------------------

    print("\n========== SAVED ARTIFACTS ==========")
    print("Model:", model_path)
    print("Metadata:", metadata_path)
    print("Metrics:", metrics_path)
    print("Predictions:", predictions_path)

    print(f"\n{model_name} successfully trained!")

    return model, metrics


# ============================================================
# PUBLIC TRAINING FUNCTIONS
# ============================================================

def train_baseline():
    """Train Model A using the original training dataset."""

    return train_model(
        model_name="catboost_baseline",
        include_current=False,
    )


def train_retrained():
    """Train a new CatBoost model after drift detection."""

    return train_model(
        model_name="catboost_retrained",
        include_current=True,
    )


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    train_baseline()
