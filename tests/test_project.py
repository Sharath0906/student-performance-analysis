
import unittest
import pandas as pd
import numpy as np
import joblib
import math

from pathlib import Path

from utils.data_loader import prepare_data
from utils.prediction import (
    performance_level,
    academic_suggestions
)


project_folder = Path(__file__).resolve().parent.parent


class TestStudentAnalytics(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.raw_data = pd.read_csv(
            project_folder / "data" / "students.csv"
        )

        cls.cleaned_data = pd.read_csv(
            project_folder / "data" / "cleaned_students.csv"
        )

        cls.model = joblib.load(
            project_folder / "models" / "performance_model.pkl"
        )


    # Test 1: Dataset is not empty
    def test_dataset_not_empty(self):

        self.assertFalse(self.cleaned_data.empty)


    # Test 2: Required columns
    def test_required_columns(self):

        required_columns = [
            "Hours_Studied",
            "Attendance",
            "Previous_Scores",
            "Exam_Score",
            "Performance_Level",
            "Attendance_Level",
            "Result"
        ]

        for column in required_columns:

            self.assertIn(
                column,
                self.cleaned_data.columns
            )


    # Test 3: Missing values
    def test_missing_values(self):

        self.assertEqual(
            self.cleaned_data.isnull().sum().sum(),
            0
        )


    # Test 4: Attendance range
    def test_attendance_range(self):

        valid = self.cleaned_data[
            "Attendance"
        ].between(0, 100).all()

        self.assertTrue(valid)


    # Test 5: Numerical values
    def test_finite_numeric_values(self):

        numeric_data = self.cleaned_data.select_dtypes(
            include="number"
        )

        self.assertTrue(
            np.isfinite(numeric_data.to_numpy()).all()
        )


    # Test 6: Performance classification
    def test_performance_level(self):

        self.assertEqual(
            performance_level(80), "Excellent"
        )

        self.assertEqual(
            performance_level(70), "Good"
        )

        self.assertEqual(
            performance_level(60), "Average"
        )

        self.assertEqual(
            performance_level(40), "Below Average"
        )

        self.assertEqual(
            performance_level(39), "Poor"
        )


    # Test 7: Dataset preprocessing
    def test_prepare_data(self):

        sample = self.raw_data.head(100).copy()

        cleaned = prepare_data(sample)

        self.assertFalse(cleaned.empty)

        for column in [
            "Performance_Level",
            "Attendance_Level",
            "Result"
        ]:

            self.assertIn(column, cleaned.columns)


    # Test 8: Missing required column
    def test_invalid_dataset(self):

        sample = self.raw_data.head(10).drop(
            columns=["Exam_Score"]
        )

        with self.assertRaises(ValueError):

            prepare_data(sample)


    # Test 9: Study hours slider calculation
    def test_study_hours_range(self):

        maximum = self.cleaned_data[
            "Hours_Studied"
        ].max()

        max_hours = max(
            1, math.ceil(float(maximum))
        )

        self.assertGreaterEqual(
            max_hours,
            maximum
        )


    # Test 10: Model feature count
    def test_model_features(self):

        self.assertEqual(
            len(self.model.feature_names_in_),
            19
        )


    # Test 11: Single student prediction
    def test_model_prediction(self):

        features = list(
            self.model.feature_names_in_
        )

        sample = self.raw_data[features].head(1)

        prediction = self.model.predict(sample)

        self.assertEqual(len(prediction), 1)

        self.assertTrue(
            math.isfinite(float(prediction[0]))
        )


    # Test 12: Multiple student predictions
    def test_multiple_predictions(self):

        features = list(
            self.model.feature_names_in_
        )

        sample = self.raw_data[features].head(10)

        predictions = self.model.predict(sample)

        self.assertEqual(len(predictions), 10)

        self.assertTrue(
            np.isfinite(predictions).all()
        )


    # Test 13: Academic suggestions
    def test_academic_suggestions(self):

        student = {
            "Hours_Studied": 10,
            "Attendance": 60,
            "Sleep_Hours": 5,
            "Previous_Scores": 45,
            "Motivation_Level": "Low"
        }

        suggestions = academic_suggestions(student)

        self.assertEqual(len(suggestions), 5)


    # Test 14: Evaluation reports
    def test_evaluation_reports(self):

        reports_folder = project_folder / "reports"

        files = [
            "model_comparison.csv",
            "model_evaluation.csv",
            "predictions.csv"
        ]

        for file in files:

            file_path = reports_folder / file

            self.assertTrue(file_path.exists())

            report = pd.read_csv(file_path)

            self.assertFalse(report.empty)


    # Test 15: Evaluation metrics
    def test_evaluation_metrics(self):

        evaluation = pd.read_csv(
            project_folder /
            "reports" /
            "model_evaluation.csv"
        )

        metrics = evaluation.iloc[0]

        self.assertGreaterEqual(metrics["MAE"], 0)

        self.assertGreaterEqual(metrics["MSE"], 0)

        self.assertGreaterEqual(metrics["RMSE"], 0)

        self.assertLessEqual(metrics["R2"], 1)

        self.assertTrue(
            math.isclose(
                metrics["RMSE"] ** 2,
                metrics["MSE"],
                rel_tol=1e-5,
                abs_tol=1e-5
            )
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
