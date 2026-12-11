
import unittest
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from utils.data_loader import prepare_data

from utils.what_if import predict_score

from utils.target_planner import (
    generate_scenarios,
    evaluate_scenarios,
    find_best_scenarios
)

from utils.explainability import (
    load_explainer,
    calculate_shap
)


# Project paths

project_folder = Path(__file__).resolve().parent.parent

raw_path = project_folder / "data" / "students.csv"

cleaned_path = project_folder / "data" / "cleaned_students.csv"

model_path = project_folder / "models" / "performance_model.pkl"

reports_folder = project_folder / "reports"


class TestAdvancedFeatures(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        # Load the dataset and trained model once

        cls.raw_data = pd.read_csv(raw_path)

        cls.cleaned_data = pd.read_csv(cleaned_path)

        cls.model = joblib.load(model_path)

        cls.features = list(cls.model.feature_names_in_)

        # Sample student for testing

        student = {

            "Hours_Studied": 20,
            "Attendance": 80,
            "Parental_Involvement": "Medium",
            "Access_to_Resources": "Medium",
            "Extracurricular_Activities": "Yes",
            "Sleep_Hours": 7,
            "Previous_Scores": 75,
            "Motivation_Level": "Medium",
            "Internet_Access": "Yes",
            "Tutoring_Sessions": 2,
            "Family_Income": "Medium",
            "Teacher_Quality": "Medium",
            "School_Type": "Public",
            "Peer_Influence": "Neutral",
            "Physical_Activity": 3,
            "Learning_Disabilities": "No",
            "Parental_Education_Level": "College",
            "Distance_from_Home": "Near",
            "Gender": "Male"

        }

        cls.student = pd.DataFrame([student])


    # ----------------------------------------
    # DATA QUALITY TESTS
    # ----------------------------------------

    def test_01_original_dataset_preserved(self):

        self.assertEqual(
            len(self.raw_data),
            6607
        )

        self.assertEqual(
            self.raw_data["Exam_Score"].max(),
            101
        )


    def test_02_no_records_lost(self):

        self.assertEqual(
            len(self.raw_data),
            len(self.cleaned_data)
        )


    def test_03_cleaned_score_range(self):

        self.assertTrue(
            self.cleaned_data["Exam_Score"]
            .between(0, 100)
            .all()
        )


    def test_04_score_correction(self):

        self.assertEqual(
            self.cleaned_data["Exam_Score"].max(),
            100
        )


    def test_05_uploaded_score_correction(self):

        sample = self.raw_data.head(3).copy()

        sample["Exam_Score"] = [101, 105, 90]

        cleaned = prepare_data(sample)

        self.assertEqual(
            cleaned["Exam_Score"].tolist(),
            [100, 100, 90]
        )

        # Original input should remain unchanged

        self.assertEqual(
            sample["Exam_Score"].tolist(),
            [101, 105, 90]
        )


    def test_06_missing_target_column(self):

        sample = self.raw_data.head(5).copy()

        sample = sample.drop(
            columns=["Exam_Score"]
        )

        with self.assertRaises(ValueError):

            prepare_data(sample)


    def test_07_empty_dataset(self):

        with self.assertRaises(ValueError):

            prepare_data(pd.DataFrame())


    def test_08_invalid_attendance(self):

        sample = self.raw_data.head(3).copy()

        sample["Attendance"] = [80, 150, 90]

        cleaned = prepare_data(sample)

        self.assertEqual(len(cleaned), 2)

        self.assertTrue(
            cleaned["Attendance"]
            .between(0, 100)
            .all()
        )


    # ----------------------------------------
    # PREDICTION AND WHAT-IF TESTS
    # ----------------------------------------

    def test_09_model_feature_count(self):

        self.assertEqual(
            len(self.features),
            19
        )


    def test_10_valid_prediction(self):

        score = predict_score(
            self.model,
            self.student
        )

        self.assertTrue(
            np.isfinite(score)
        )


    def test_11_prediction_consistency(self):

        first = predict_score(
            self.model,
            self.student
        )

        second = predict_score(
            self.model,
            self.student
        )

        self.assertAlmostEqual(
            first,
            second,
            places=8
        )


    def test_12_what_if_without_changes(self):

        original = predict_score(
            self.model,
            self.student
        )

        modified = predict_score(
            self.model,
            self.student.copy()
        )

        self.assertAlmostEqual(
            original,
            modified,
            places=8
        )


    def test_13_what_if_modified_inputs(self):

        modified = self.student.copy()

        modified["Hours_Studied"] = 30

        modified["Attendance"] = 95

        modified["Tutoring_Sessions"] = 5

        original_score = predict_score(
            self.model,
            self.student
        )

        modified_score = predict_score(
            self.model,
            modified
        )

        self.assertTrue(
            np.isfinite(modified_score)
        )

        # Expected behavior of the current model

        self.assertGreater(
            modified_score,
            original_score
        )


    def test_14_original_student_unchanged(self):

        original = self.student.copy()

        modified = self.student.copy()

        modified["Hours_Studied"] = 35

        predict_score(
            self.model,
            modified
        )

        pd.testing.assert_frame_equal(
            self.student,
            original
        )


    # ----------------------------------------
    # TARGET SCORE PLANNER TESTS
    # ----------------------------------------

    def test_15_scenario_generation(self):

        limits = {

            "hours": 22,
            "attendance": 82,
            "tutoring": 4

        }

        scenarios = generate_scenarios(
            self.student.iloc[0],
            limits
        )

        # 3 x 3 x 3 possible combinations

        self.assertEqual(
            len(scenarios),
            27
        )


    def test_16_scenario_limits(self):

        limits = {

            "hours": 25,
            "attendance": 90,
            "tutoring": 5

        }

        scenarios = generate_scenarios(
            self.student.iloc[0],
            limits
        )

        self.assertTrue(
            scenarios["Hours_Studied"]
            .between(20, 25)
            .all()
        )

        self.assertTrue(
            scenarios["Attendance"]
            .between(80, 90)
            .all()
        )

        self.assertTrue(
            scenarios["Tutoring_Sessions"]
            .between(2, 5)
            .all()
        )


    def test_17_scenario_predictions(self):

        limits = {

            "hours": 25,
            "attendance": 85,
            "tutoring": 4

        }

        scenarios = generate_scenarios(
            self.student.iloc[0],
            limits
        )

        evaluated = evaluate_scenarios(
            self.model,
            scenarios,
            self.student.iloc[0]
        )

        self.assertEqual(
            len(evaluated),
            len(scenarios)
        )

        self.assertTrue(
            np.isfinite(
                evaluated["Predicted_Score"]
            ).all()
        )

        self.assertTrue(
            (evaluated["Effort_Score"] >= 0).all()
        )


    def test_18_achievable_target(self):

        limits = {

            "hours": 40,
            "attendance": 100,
            "tutoring": 10

        }

        scenarios = generate_scenarios(
            self.student.iloc[0],
            limits
        )

        evaluated = evaluate_scenarios(
            self.model,
            scenarios,
            self.student.iloc[0]
        )

        plans = find_best_scenarios(
            evaluated,
            75
        )

        self.assertFalse(plans.empty)

        self.assertTrue(
            (plans["Predicted_Score"] >= 75).all()
        )

        self.assertLessEqual(
            len(plans),
            5
        )


    def test_19_unachievable_target(self):

        limits = {

            "hours": 22,
            "attendance": 82,
            "tutoring": 3

        }

        scenarios = generate_scenarios(
            self.student.iloc[0],
            limits
        )

        evaluated = evaluate_scenarios(
            self.model,
            scenarios,
            self.student.iloc[0]
        )

        plans = find_best_scenarios(
            evaluated,
            100
        )

        self.assertTrue(plans.empty)


    def test_20_best_plan_effort(self):

        scenarios = pd.DataFrame({

            "Predicted_Score": [76, 77, 78, 74],

            "Effort_Score": [0.5, 0.2, 0.8, 0.1]

        })

        plans = find_best_scenarios(
            scenarios,
            75
        )

        self.assertAlmostEqual(
            plans.iloc[0]["Effort_Score"],
            0.2
        )

        self.assertEqual(
            plans.iloc[0]["Predicted_Score"],
            77
        )


    # ----------------------------------------
    # SHAP EXPLANATION TESTS
    # ----------------------------------------

    def test_21_shap_model_compatibility(self):

        regressor = self.model.steps[-1][1]

        self.assertTrue(
            hasattr(regressor, "coef_")
        )


    def test_22_shap_feature_count(self):

        explainer = load_explainer(

            str(model_path),

            model_path.stat().st_mtime_ns,

            str(raw_path),

            raw_path.stat().st_mtime_ns

        )

        baseline, contributions = calculate_shap(
            self.model,
            explainer,
            self.student
        )

        self.assertEqual(
            len(contributions),
            19
        )

        self.assertEqual(
            contributions["Feature"].nunique(),
            19
        )

        self.assertTrue(
            np.isfinite(baseline)
        )


    def test_23_shap_reconstruction(self):

        explainer = load_explainer(

            str(model_path),

            model_path.stat().st_mtime_ns,

            str(raw_path),

            raw_path.stat().st_mtime_ns

        )

        baseline, contributions = calculate_shap(
            self.model,
            explainer,
            self.student
        )

        reconstructed = (
            baseline
            + contributions["SHAP Value"].sum()
        )

        predicted = predict_score(
            self.model,
            self.student
        )

        self.assertTrue(
            np.isclose(
                reconstructed,
                predicted,
                atol=0.0001,
                rtol=0
            )
        )

        self.assertTrue(
            np.allclose(
                contributions["Importance"],
                contributions["SHAP Value"].abs()
            )
        )


    # ----------------------------------------
    # MODEL REPORT TESTS
    # ----------------------------------------

    def test_24_model_comparison_report(self):

        comparison = pd.read_csv(
            reports_folder / "model_comparison.csv"
        )

        evaluation = pd.read_csv(
            reports_folder / "model_evaluation.csv"
        )

        self.assertEqual(
            len(comparison),
            5
        )

        self.assertEqual(
            comparison["Model"].nunique(),
            5
        )

        self.assertTrue(
            np.isfinite(comparison["CV_RMSE"]).all()
        )

        best_model = comparison.loc[
            comparison["CV_RMSE"].idxmin(),
            "Model"
        ]

        self.assertEqual(
            best_model,
            evaluation.iloc[0]["Model"]
        )


    def test_25_evaluation_report_consistency(self):

        evaluation = pd.read_csv(
            reports_folder / "model_evaluation.csv"
        )

        predictions = pd.read_csv(
            reports_folder / "predictions.csv"
        )

        self.assertEqual(
            len(predictions),
            1322
        )

        self.assertTrue(
            predictions["Actual_Score"]
            .between(0, 100)
            .all()
        )

        self.assertTrue(
            np.isfinite(
                predictions["Predicted_Score"]
            ).all()
        )

        actual = predictions["Actual_Score"]

        predicted = predictions["Predicted_Score"]

        errors = actual - predicted

        mae = np.mean(np.abs(errors))

        mse = np.mean(errors ** 2)

        rmse = np.sqrt(mse)

        r2 = 1 - (
            np.sum(errors ** 2)
            / np.sum((actual - actual.mean()) ** 2)
        )

        metrics = evaluation.iloc[0]

        self.assertAlmostEqual(
            mae,
            metrics["MAE"],
            places=4
        )

        self.assertAlmostEqual(
            mse,
            metrics["MSE"],
            places=4
        )

        self.assertAlmostEqual(
            rmse,
            metrics["RMSE"],
            places=4
        )

        self.assertAlmostEqual(
            r2,
            metrics["R2"],
            places=4
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
