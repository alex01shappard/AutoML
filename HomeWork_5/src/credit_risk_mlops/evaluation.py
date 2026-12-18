from pathlib import Path
import json

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from pycaret.classification import load_model

from scipy.stats import binomtest, ttest_rel

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

# Illustrative business assumptions, not measured real-world costs.
FALSE_NEGATIVE_COST = 500
FALSE_POSITIVE_COST = 50


def load_test_data():
    """Load the independent test dataset."""
    test_path = DATA_DIR / "test.csv"

    if not test_path.exists():
        raise FileNotFoundError(f"Test data not found: {test_path}")

    test = pd.read_csv(test_path)

    if "target" not in test.columns:
        raise ValueError("Column 'target' is missing from test.csv")

    X = test.drop(columns=["target"]).copy()
    y = pd.to_numeric(test["target"], errors="raise").astype(int).to_numpy()

    # Keep categorical values consistent with CatBoost training.
    for column in X.columns:
        if (
            pd.api.types.is_object_dtype(X[column].dtype)
            or isinstance(X[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(X[column].dtype)
        ):
            X[column] = (
                X[column]
                .where(X[column].notna(), "MISSING")
                .astype(str)
            )

    return X, y


def load_models():
    """Load the exact model artifacts that were registered in MLflow."""
    catboost_path = MODEL_DIR / "catboost_baseline.cbm"
    pycaret_path = MODEL_DIR / "pycaret_candidate"

    if not catboost_path.exists():
        raise FileNotFoundError(f"Model A not found: {catboost_path}")

    if not (MODEL_DIR / "pycaret_candidate.pkl").exists():
        raise FileNotFoundError(
            f"Model B not found: {MODEL_DIR / 'pycaret_candidate.pkl'}"
        )

    model_a = CatBoostClassifier()
    model_a.load_model(str(catboost_path))

    model_b = load_model(str(pycaret_path))

    return model_a, model_b


def get_positive_probability(model, X):
    """Extract probability of class 1, which represents a bad credit."""
    probabilities = np.asarray(model.predict_proba(X))

    if probabilities.ndim == 1:
        return probabilities.astype(float)

    classes = getattr(model, "classes_", None)

    if classes is None and hasattr(model, "steps"):
        final_estimator = model.steps[-1][1]
        classes = getattr(final_estimator, "classes_", None)

    if classes is not None:
        classes = list(classes)
        positive_indices = [
            index for index, value in enumerate(classes)
            if str(value) == "1"
        ]

        if positive_indices:
            positive_index = positive_indices[0]
        else:
            positive_index = 1
    else:
        positive_index = 1

    if probabilities.shape[1] <= positive_index:
        raise ValueError(
            "Could not identify the probability column for class 1"
        )

    return probabilities[:, positive_index].astype(float)


def predict_model(model, X):
    """Return class predictions and positive-class probabilities."""
    predictions = np.asarray(model.predict(X)).reshape(-1)
    predictions = pd.to_numeric(
        pd.Series(predictions),
        errors="raise"
    ).astype(int).to_numpy()

    probabilities = get_positive_probability(model, X)

    if len(predictions) != len(X) or len(probabilities) != len(X):
        raise ValueError("Prediction count does not match test row count")

    return predictions, np.clip(probabilities, 0.0, 1.0)


def calculate_metrics(y_true, predictions, probabilities):
    """Calculate classification and illustrative business metrics."""
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    approved = int(np.sum(predictions == 0))
    rejected = int(np.sum(predictions == 1))

    estimated_cost = (
        fn * FALSE_NEGATIVE_COST
        + fp * FALSE_POSITIVE_COST
    )

    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "business_metrics": {
            "approved_applications": approved,
            "rejected_applications": rejected,
            "approval_rate": float(approved / len(y_true)),
            "bad_rate_among_approved": (
                float(fn / approved) if approved else None
            ),
            "estimated_cost_units": int(estimated_cost),
            "estimated_cost_per_application": float(
                estimated_cost / len(y_true)
            ),
        },
    }


def calculate_per_row_log_loss(y_true, probabilities):
    """Calculate binary log loss separately for each observation."""
    epsilon = 1e-15
    probabilities = np.clip(probabilities, epsilon, 1 - epsilon)

    return -(
        y_true * np.log(probabilities)
        + (1 - y_true) * np.log(1 - probabilities)
    )


def calculate_statistical_tests(
    y_true,
    predictions_a,
    predictions_b,
    probabilities_a,
    probabilities_b
):
    """Use paired tests because both models predict the same test rows."""
    correct_a = predictions_a == y_true
    correct_b = predictions_b == y_true

    # Discordant pairs: one model is right and the other is wrong.
    a_wrong_b_correct = int(np.sum((~correct_a) & correct_b))
    a_correct_b_wrong = int(np.sum(correct_a & (~correct_b)))

    discordant_pairs = a_wrong_b_correct + a_correct_b_wrong

    if discordant_pairs:
        mcnemar_p_value = float(
            binomtest(
                k=a_wrong_b_correct,
                n=discordant_pairs,
                p=0.5,
                alternative="two-sided"
            ).pvalue
        )
    else:
        mcnemar_p_value = 1.0

    # Paired t-test of per-observation log loss.
    losses_a = calculate_per_row_log_loss(y_true, probabilities_a)
    losses_b = calculate_per_row_log_loss(y_true, probabilities_b)

    ttest_result = ttest_rel(losses_a, losses_b)

    return {
        "mcnemar_exact_test": {
            "a_wrong_b_correct": a_wrong_b_correct,
            "a_correct_b_wrong": a_correct_b_wrong,
            "discordant_pairs": discordant_pairs,
            "p_value": mcnemar_p_value,
            "significant_at_0_05": bool(mcnemar_p_value < 0.05),
            "interpretation": (
                "Model B has significantly more corrected errors"
                if (
                    mcnemar_p_value < 0.05
                    and a_wrong_b_correct > a_correct_b_wrong
                )
                else (
                    "Model A has significantly more corrected errors"
                    if (
                        mcnemar_p_value < 0.05
                        and a_correct_b_wrong > a_wrong_b_correct
                    )
                    else "No statistically significant difference in paired errors"
                )
            ),
        },
        "paired_t_test_log_loss": {
            "mean_log_loss_a": float(np.mean(losses_a)),
            "mean_log_loss_b": float(np.mean(losses_b)),
            "mean_difference_b_minus_a": float(
                np.mean(losses_b - losses_a)
            ),
            "t_statistic": (
                float(ttest_result.statistic)
                if np.isfinite(ttest_result.statistic) else None
            ),
            "p_value": (
                float(ttest_result.pvalue)
                if np.isfinite(ttest_result.pvalue) else None
            ),
            "significant_at_0_05": bool(
                np.isfinite(ttest_result.pvalue)
                and ttest_result.pvalue < 0.05
            ),
        },
    }


def load_registry_metadata():
    """Read the registry versions recorded during model registration."""
    path = REPORT_DIR / "mlflow_registry_report.json"

    if not path.exists():
        return {"available": False}

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def main():
    print("=" * 65)
    print("OFFLINE A/B TEST: CREDIT RISK MODELS")
    print("=" * 65)

    X_test, y_true = load_test_data()
    model_a, model_b = load_models()

    print("Test observations:", len(X_test))
    print("Features:", len(X_test.columns))
    print("\nGenerating predictions...")

    predictions_a, probabilities_a = predict_model(model_a, X_test)
    predictions_b, probabilities_b = predict_model(model_b, X_test)

    metrics_a = calculate_metrics(
        y_true,
        predictions_a,
        probabilities_a
    )

    metrics_b = calculate_metrics(
        y_true,
        predictions_b,
        probabilities_b
    )

    statistical_tests = calculate_statistical_tests(
        y_true,
        predictions_a,
        predictions_b,
        probabilities_a,
        probabilities_b
    )

    # Promotion is recommended only when B improves F1 and business cost,
    # and its paired classification errors are significantly better.
    f1_improved = metrics_b["f1"] > metrics_a["f1"]
    business_cost_reduced = (
        metrics_b["business_metrics"]["estimated_cost_units"]
        < metrics_a["business_metrics"]["estimated_cost_units"]
    )

    paired_test = statistical_tests["mcnemar_exact_test"]
    statistically_better = (
        paired_test["significant_at_0_05"]
        and paired_test["a_wrong_b_correct"]
        > paired_test["a_correct_b_wrong"]
    )

    promote_b = (
        f1_improved
        and business_cost_reduced
        and statistically_better
    )

    decision = (
        "PROMOTE_MODEL_B_TO_PRODUCTION"
        if promote_b
        else "KEEP_MODEL_A_IN_PRODUCTION"
    )

    # Save row-level results for reproducibility and further analysis.
    predictions_df = pd.DataFrame({
        "y_true": y_true,
        "prediction_a": predictions_a,
        "probability_a": probabilities_a,
        "correct_a": (predictions_a == y_true),
        "log_loss_a": calculate_per_row_log_loss(
            y_true, probabilities_a
        ),
        "prediction_b": predictions_b,
        "probability_b": probabilities_b,
        "correct_b": (predictions_b == y_true),
        "log_loss_b": calculate_per_row_log_loss(
            y_true, probabilities_b
        ),
    })

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    predictions_path = REPORT_DIR / "ab_test_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)

    comparison_df = pd.DataFrame([
        {
            "model": "A - CatBoost baseline",
            "accuracy": metrics_a["accuracy"],
            "precision": metrics_a["precision"],
            "recall": metrics_a["recall"],
            "f1": metrics_a["f1"],
            "roc_auc": metrics_a["roc_auc"],
            "tn": metrics_a["confusion_matrix"]["tn"],
            "fp": metrics_a["confusion_matrix"]["fp"],
            "fn": metrics_a["confusion_matrix"]["fn"],
            "tp": metrics_a["confusion_matrix"]["tp"],
            "estimated_cost_units": (
                metrics_a["business_metrics"]["estimated_cost_units"]
            ),
        },
        {
            "model": "B - PyCaret candidate",
            "accuracy": metrics_b["accuracy"],
            "precision": metrics_b["precision"],
            "recall": metrics_b["recall"],
            "f1": metrics_b["f1"],
            "roc_auc": metrics_b["roc_auc"],
            "tn": metrics_b["confusion_matrix"]["tn"],
            "fp": metrics_b["confusion_matrix"]["fp"],
            "fn": metrics_b["confusion_matrix"]["fn"],
            "tp": metrics_b["confusion_matrix"]["tp"],
            "estimated_cost_units": (
                metrics_b["business_metrics"]["estimated_cost_units"]
            ),
        },
    ])

    comparison_path = REPORT_DIR / "ab_test_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    report = {
        "experiment_type": "offline_paired_test_set_simulation",
        "test_samples": int(len(y_true)),
        "positive_class": 1,
        "positive_class_description": "Bad credit",
        "registry": load_registry_metadata(),
        "models": {
            "A_CatBoost_baseline": metrics_a,
            "B_PyCaret_candidate": metrics_b,
        },
        "statistical_tests": statistical_tests,
        "business_assumptions": {
            "false_negative_cost_units": FALSE_NEGATIVE_COST,
            "false_positive_cost_units": FALSE_POSITIVE_COST,
            "false_negative_definition": (
                "Bad borrower predicted as good: risky approval"
            ),
            "false_positive_definition": (
                "Good borrower predicted as bad: lost opportunity"
            ),
            "note": (
                "Illustrative cost assumptions for the educational project; "
                "they are not measured real-world financial losses."
            ),
        },
        "promotion_checks": {
            "model_b_f1_improved": bool(f1_improved),
            "model_b_business_cost_reduced": bool(business_cost_reduced),
            "model_b_paired_errors_significantly_better": bool(
                statistically_better
            ),
        },
        "decision": decision,
        "decision_note": (
            "The recommendation is based on the stated educational rule. "
            "This is an offline comparison on one shared test set, not a "
            "live randomized online A/B experiment."
        ),
    }

    report_path = REPORT_DIR / "ab_test_report.json"
    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n========== MODEL A: CATBOOST ==========")
    print(json.dumps(metrics_a, indent=4, ensure_ascii=False))

    print("\n========== MODEL B: PYCARET ==========")
    print(json.dumps(metrics_b, indent=4, ensure_ascii=False))

    print("\n========== STATISTICAL TESTS ==========")
    print(json.dumps(statistical_tests, indent=4, ensure_ascii=False))

    print("\n========== A/B DECISION ==========")
    print("Decision:", decision)
    print("Promotion checks:")
    print(json.dumps(
        report["promotion_checks"],
        indent=4,
        ensure_ascii=False
    ))

    print("\n========== SAVED REPORTS ==========")
    print("JSON report:", report_path)
    print("Comparison CSV:", comparison_path)
    print("Predictions CSV:", predictions_path)

    print("\nOffline A/B evaluation completed successfully.")


if __name__ == "__main__":
    main()
