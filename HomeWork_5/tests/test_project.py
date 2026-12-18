import json
import unittest
from pathlib import Path

import pandas as pd

import app


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"
MODEL_DIR = PROJECT_ROOT / "models"


class TestCreditRiskMLOpsProject(unittest.TestCase):

    def test_required_model_artifacts_exist(self):
        self.assertTrue(
            (MODEL_DIR / "catboost_baseline.cbm").exists()
        )
        self.assertTrue(
            (MODEL_DIR / "catboost_retrained.cbm").exists()
        )
        self.assertTrue(
            (MODEL_DIR / "pycaret_candidate.pkl").exists()
        )

    def test_dataset_splits_exist(self):
        for filename in [
            "train.csv",
            "reference.csv",
            "current.csv",
            "test.csv",
        ]:
            with self.subTest(filename=filename):
                self.assertTrue(
                    (PROJECT_ROOT / "data" / filename).exists()
                )

    def test_dataset_shapes_and_target(self):
        train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
        test = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")

        self.assertEqual(train.shape, (600, 21))
        self.assertEqual(test.shape, (200, 21))
        self.assertIn("target", train.columns)
        self.assertIn("target", test.columns)
        self.assertEqual(set(train["target"].unique()), {0, 1})

    def test_registry_report_has_expected_stages(self):
        path = REPORT_DIR / "mlflow_registry_report.json"
        self.assertTrue(path.exists())

        with open(path, encoding="utf-8") as file:
            report = json.load(file)

        models = report["models"]

        self.assertEqual(
            models["CreditRiskCatBoost"]["stage"],
            "Production"
        )
        self.assertEqual(
            models["CreditRiskPyCaret"]["stage"],
            "Staging"
        )

    def test_ab_test_report_has_expected_decision(self):
        path = REPORT_DIR / "ab_test_report.json"
        self.assertTrue(path.exists())

        with open(path, encoding="utf-8") as file:
            report = json.load(file)

        self.assertEqual(report["test_samples"], 200)
        self.assertEqual(
            report["decision"],
            "KEEP_MODEL_A_IN_PRODUCTION"
        )

        self.assertIn(
            "A_CatBoost_baseline",
            report["models"]
        )
        self.assertIn(
            "B_PyCaret_candidate",
            report["models"]
        )

        self.assertIn(
            "mcnemar_exact_test",
            report["statistical_tests"]
        )
        self.assertIn(
            "paired_t_test_log_loss",
            report["statistical_tests"]
        )

    def test_ab_predictions_have_200_rows(self):
        path = REPORT_DIR / "ab_test_predictions.csv"
        self.assertTrue(path.exists())

        predictions = pd.read_csv(path)

        self.assertEqual(len(predictions), 200)

        required_columns = {
            "y_true",
            "prediction_a",
            "probability_a",
            "prediction_b",
            "probability_b",
        }

        self.assertTrue(
            required_columns.issubset(predictions.columns)
        )

    def test_promotion_report_matches_ab_decision(self):
        path = REPORT_DIR / "mlflow_promotion_report.json"
        self.assertTrue(path.exists())

        with open(path, encoding="utf-8") as file:
            report = json.load(file)

        self.assertEqual(
            report["decision"],
            "KEEP_MODEL_A_IN_PRODUCTION"
        )
        self.assertEqual(
            report["models"]["A"]["stage"],
            "Production"
        )
        self.assertEqual(
            report["models"]["B"]["stage"],
            "Staging"
        )

    def test_input_preprocessing(self):
        train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
        features = train.drop(columns=["target"]).iloc[0].to_dict()

        result = app.prepare_input_features(features)

        self.assertEqual(result.shape, (1, 20))
        self.assertEqual(
            list(result.columns),
            app.FEATURE_COLUMNS
        )

        for column in app.CATEGORICAL_COLUMNS:
            self.assertTrue(
                pd.api.types.is_string_dtype(result[column].dtype)
            )

    def test_input_preprocessing_rejects_missing_feature(self):
        train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
        features = train.drop(columns=["target"]).iloc[0].to_dict()

        features.pop(app.FEATURE_COLUMNS[0])

        with self.assertRaises(ValueError):
            app.prepare_input_features(features)

    def test_input_preprocessing_rejects_unknown_feature(self):
        train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
        features = train.drop(columns=["target"]).iloc[0].to_dict()

        features["unexpected_feature"] = 123

        with self.assertRaises(ValueError):
            app.prepare_input_features(features)

    def test_traffic_assignment_at_70_30(self):
        previous = app.traffic_config["model_a_percent"]

        try:
            app.traffic_config["model_a_percent"] = 70

            self.assertEqual(
                app.assign_model("ab-test-user-001")[0],
                "A"
            )
            self.assertEqual(
                app.assign_model("ab-test-user-002")[0],
                "B"
            )
        finally:
            app.traffic_config["model_a_percent"] = previous

    def test_traffic_assignment_at_50_50(self):
        previous = app.traffic_config["model_a_percent"]

        try:
            app.traffic_config["model_a_percent"] = 50

            self.assertEqual(
                app.assign_model("ab-test-user-003")[0],
                "A"
            )
            self.assertEqual(
                app.assign_model("ab-test-user-008")[0],
                "B"
            )
        finally:
            app.traffic_config["model_a_percent"] = previous

    def test_same_user_always_gets_same_assignment(self):
        previous = app.traffic_config["model_a_percent"]

        try:
            app.traffic_config["model_a_percent"] = 50

            first = app.assign_model("stable-user-123")
            second = app.assign_model("stable-user-123")

            self.assertEqual(first, second)
        finally:
            app.traffic_config["model_a_percent"] = previous


if __name__ == "__main__":
    unittest.main(verbosity=2)
