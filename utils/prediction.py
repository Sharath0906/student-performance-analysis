
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import math

from pathlib import Path
from utils.logger import logger


# Project paths
project_folder = Path(__file__).resolve().parent.parent

model_path = project_folder / "models" / "performance_model.pkl"

reports_folder = project_folder / "reports"


# Load trained machine learning model
@st.cache_resource
def load_model(model_file, modified_time):

    model = joblib.load(model_file)

    if not hasattr(model, "predict"):
        raise ValueError("Invalid machine learning model.")

    logger.info("Machine learning model loaded successfully.")

    return model


# Determine performance level
def performance_level(score):

    if score >= 80:
        return "Excellent"

    elif score >= 70:
        return "Good"

    elif score >= 60:
        return "Average"

    elif score >= 40:
        return "Below Average"

    else:
        return "Poor"


# Student input form
def student_input():

    with st.form("student_details"):

        st.subheader("Academic Details")

        col1, col2, col3 = st.columns(3)

        with col1:

            hours = st.slider(
                "Study Hours per Week", 0, 50, 20
            )

            attendance = st.slider(
                "Attendance (%)", 0, 100, 80
            )

        with col2:

            previous_scores = st.slider(
                "Previous Exam Score", 0, 100, 75
            )

            tutoring = st.number_input(
                "Tutoring Sessions", 0, 15, 2
            )

        with col3:

            motivation = st.selectbox(
                "Motivation Level",
                ["Low", "Medium", "High"],
                index=1
            )

            school = st.selectbox(
                "School Type",
                ["Public", "Private"]
            )

        st.divider()

        st.subheader("Personal Details")

        col1, col2, col3 = st.columns(3)

        with col1:

            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            sleep = st.slider(
                "Sleep Hours per Night", 0, 12, 7
            )

        with col2:

            physical_activity = st.slider(
                "Physical Activity per Week", 0, 15, 3
            )

            extracurricular = st.selectbox(
                "Extracurricular Activities",
                ["Yes", "No"]
            )

        with col3:

            disabilities = st.selectbox(
                "Learning Disabilities",
                ["No", "Yes"]
            )

            peer = st.selectbox(
                "Peer Influence",
                ["Negative", "Neutral", "Positive"],
                index=1
            )

        st.divider()

        st.subheader("Family and Learning Environment")

        col1, col2, col3 = st.columns(3)

        with col1:

            parental_involvement = st.selectbox(
                "Parental Involvement",
                ["Low", "Medium", "High"],
                index=1
            )

            income = st.selectbox(
                "Family Income",
                ["Low", "Medium", "High"],
                index=1
            )

            parental_education = st.selectbox(
                "Parental Education Level",
                ["High School", "College", "Postgraduate"]
            )

        with col2:

            resources = st.selectbox(
                "Access to Resources",
                ["Low", "Medium", "High"],
                index=1
            )

            internet = st.selectbox(
                "Internet Access",
                ["Yes", "No"]
            )

        with col3:

            teacher = st.selectbox(
                "Teacher Quality",
                ["Low", "Medium", "High"],
                index=1
            )

            distance = st.selectbox(
                "Distance from Home",
                ["Near", "Moderate", "Far"]
            )

        submitted = st.form_submit_button(
            "Predict Exam Score",
            use_container_width=True
        )

    student = {
        "Hours_Studied": hours,
        "Attendance": attendance,
        "Parental_Involvement": parental_involvement,
        "Access_to_Resources": resources,
        "Extracurricular_Activities": extracurricular,
        "Sleep_Hours": sleep,
        "Previous_Scores": previous_scores,
        "Motivation_Level": motivation,
        "Internet_Access": internet,
        "Tutoring_Sessions": tutoring,
        "Family_Income": income,
        "Teacher_Quality": teacher,
        "School_Type": school,
        "Peer_Influence": peer,
        "Physical_Activity": physical_activity,
        "Learning_Disabilities": disabilities,
        "Parental_Education_Level": parental_education,
        "Distance_from_Home": distance,
        "Gender": gender
    }

    input_df = pd.DataFrame([student])

    return input_df, submitted


# Rule-based academic suggestions
def academic_suggestions(student):

    suggestions = []

    if student["Hours_Studied"] < 15:

        suggestions.append(
            "Consider creating a consistent study schedule."
        )

    if student["Attendance"] < 75:

        suggestions.append(
            "Try to improve class attendance."
        )

    if student["Sleep_Hours"] < 7:

        suggestions.append(
            "Consider maintaining a healthy sleep schedule."
        )

    if student["Previous_Scores"] < 60:

        suggestions.append(
            "Revise previous topics and practice regularly."
        )

    if student["Motivation_Level"] == "Low":

        suggestions.append(
            "Set achievable academic goals and seek support."
        )

    if not suggestions:

        suggestions.append(
            "Continue maintaining consistent academic habits."
        )

    return suggestions


# Display prediction result
def show_prediction(model, input_df):

    # Match the features used during model training
    required_features = list(model.feature_names_in_)

    missing_features = [
        feature for feature in required_features
        if feature not in input_df.columns
    ]

    if missing_features:

        raise ValueError(
            "Missing features: " + ", ".join(missing_features)
        )

    input_df = input_df[required_features]

    predicted_score = float(model.predict(input_df)[0])

    # Validate prediction
    if not math.isfinite(predicted_score):

        raise ValueError(
            "The model returned an invalid prediction."
        )

    level = performance_level(predicted_score)

    result = "Pass" if predicted_score >= 40 else "Fail"

    st.divider()

    st.subheader("Prediction Result")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Predicted Exam Score",
        f"{predicted_score:.2f}"
    )

    col2.metric(
        "Performance Level",
        level
    )

    col3.metric(
        "Predicted Result",
        result
    )

    progress = min(
        max(predicted_score / 100, 0.0),
        1.0
    )

    st.progress(progress)

    if predicted_score >= 80:

        st.success("Predicted performance: Excellent")

    elif predicted_score >= 70:

        st.success("Predicted performance: Good")

    elif predicted_score >= 60:

        st.info("Predicted performance: Average")

    else:

        st.warning(
            "Additional academic support may be helpful."
        )

    if predicted_score < 0 or predicted_score > 100:

        st.warning(
            "The model returned a score outside the usual "
            "0 to 100 range. Interpret it carefully."
        )

    st.divider()

    st.subheader("Academic Suggestions")

    student = input_df.iloc[0].to_dict()

    suggestions = academic_suggestions(student)

    for suggestion in suggestions:

        st.write("- " + suggestion)

    st.caption(
        "Predictions are estimates, not guaranteed exam results. "
        "Academic suggestions are based on predefined rules."
    )

    # Generate downloadable prediction report
    report = input_df.copy()

    report["Predicted_Score"] = round(predicted_score, 2)

    report["Predicted_Performance"] = level

    report["Predicted_Result"] = result

    st.download_button(
        "Download Prediction Report",
        data=report.to_csv(index=False),
        file_name="student_prediction.csv",
        mime="text/csv"
    )


# Model evaluation dashboard
def model_evaluation():

    st.header("Machine Learning Model Evaluation")

    evaluation_path = reports_folder / "model_evaluation.csv"

    comparison_path = reports_folder / "model_comparison.csv"

    predictions_path = reports_folder / "predictions.csv"

    required_files = [
        evaluation_path,
        comparison_path,
        predictions_path
    ]

    if not all(file.exists() for file in required_files):

        st.warning("Model evaluation reports are missing.")

        st.code("python train_model.py")

        return

    evaluation = pd.read_csv(evaluation_path)

    comparison = pd.read_csv(comparison_path)

    predictions = pd.read_csv(predictions_path)

    if evaluation.empty or comparison.empty or predictions.empty:

        st.warning("One or more evaluation reports are empty.")

        return

    metrics = evaluation.iloc[0]

    st.subheader("Best Performing Model")

    st.success(str(metrics["Model"]))

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "MAE",
        f'{metrics["MAE"]:.4f}'
    )

    col2.metric(
        "MSE",
        f'{metrics["MSE"]:.4f}'
    )

    col3.metric(
        "RMSE",
        f'{metrics["RMSE"]:.4f}'
    )

    col4.metric(
        "R2 Score",
        f'{metrics["R2"]:.4f}'
    )

    st.caption(
        "These metrics are calculated using the held-out test dataset."
    )

    st.divider()

    st.subheader("Model Comparison")

    comparison = comparison.sort_values("CV_RMSE")

    st.dataframe(comparison.round(4))

    fig = px.bar(
        comparison,
        x="Model",
        y="CV_RMSE",
        color="Model",
        text_auto=".3f",
        title="Regression Model Comparison"
    )

    fig.update_layout(
        showlegend=False,
        xaxis_title="Machine Learning Model",
        yaxis_title="Cross-validation RMSE"
    )

    st.plotly_chart(fig)

    st.caption(
        "Lower cross-validation RMSE indicates better "
        "performance during model selection."
    )

    st.divider()

    st.subheader("Actual vs Predicted Scores")

    fig = px.scatter(
        predictions,
        x="Actual_Score",
        y="Predicted_Score",
        opacity=0.5,
        title="Actual vs Predicted Exam Scores",
        color_discrete_sequence=["#2563EB"]
    )

    minimum = min(
        predictions["Actual_Score"].min(),
        predictions["Predicted_Score"].min()
    )

    maximum = max(
        predictions["Actual_Score"].max(),
        predictions["Predicted_Score"].max()
    )

    fig.add_shape(
        type="line",
        x0=minimum,
        y0=minimum,
        x1=maximum,
        y1=maximum,
        line=dict(
            color="red",
            dash="dash"
        )
    )

    st.plotly_chart(fig)

    st.caption(
        "Points closer to the diagonal line represent "
        "predictions closer to actual scores."
    )

    st.divider()

    st.subheader("Prediction Error Analysis")

    predictions["Error"] = (
        predictions["Actual_Score"] -
        predictions["Predicted_Score"]
    )

    fig = px.histogram(
        predictions,
        x="Error",
        nbins=30,
        title="Distribution of Prediction Errors",
        color_discrete_sequence=["#2563EB"]
    )

    fig.update_layout(
        xaxis_title="Prediction Error",
        yaxis_title="Frequency"
    )

    st.plotly_chart(fig)

    st.subheader("Test Dataset Predictions")

    st.dataframe(predictions.round(2))

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            "Download Model Evaluation",
            data=evaluation.to_csv(index=False),
            file_name="model_evaluation.csv",
            mime="text/csv"
        )

    with col2:

        st.download_button(
            "Download Test Predictions",
            data=predictions.to_csv(index=False),
            file_name="test_predictions.csv",
            mime="text/csv"
        )


# Main prediction page

def prediction_page():

    st.title("Student Performance Prediction")

    st.write(
        "Estimate examination scores using academic, "
        "personal and learning-related factors."
    )

    st.caption(
        "Machine learning based examination score estimation."
    )

    if not model_path.exists():

        st.error("Trained machine learning model not found.")

        st.write("Run the following command:")

        st.code("python train_model.py")

        logger.warning("Trained model file is missing.")

        return

    try:

        model = load_model(
            str(model_path),
            model_path.stat().st_mtime_ns
        )

        input_df, submitted = student_input()

        if submitted:

            st.session_state["prediction_input"] = input_df

        if "prediction_input" in st.session_state:

            with st.spinner("Predicting exam score..."):

                show_prediction(
                    model,
                    st.session_state["prediction_input"]
                )

            st.divider()

            st.subheader("Explore Your Prediction")

            st.write(
                "Use the advanced analytics tools to "
                "understand and explore your predicted score."
            )

            col1, col2, col3 = st.columns(3)

            with col1:

                st.markdown("**What-if Analysis**")

                st.caption(
                    "Explore changes in academic factors."
                )

                st.button(
                    "Explore Scenarios",
                    key="open_whatif",
                    use_container_width=True,
                    on_click=open_page,
                    args=("What-if Analysis",)
                )

            with col2:

                st.markdown("**Target Score Planner**")

                st.caption(
                    "Explore possible paths to a target score."
                )

                st.button(
                    "Create a Plan",
                    key="open_planner",
                    use_container_width=True,
                    on_click=open_page,
                    args=("Target Score Planner",)
                )

            with col3:

                st.markdown("**Explainable AI**")

                st.caption(
                    "Understand individual feature contributions."
                )

                st.button(
                    "Explain Prediction",
                    key="open_explanation",
                    use_container_width=True,
                    on_click=open_page,
                    args=("Prediction Explanation",)
                )

    except Exception:

        logger.exception(
            "Model loading or prediction failed."
        )

        st.error(
            "Unable to generate a prediction. "
            "Check the application logs."
        )


def open_page(page):

    st.session_state["navigation"] = page
