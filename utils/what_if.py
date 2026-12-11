
import streamlit as st
import pandas as pd
import plotly.express as px
import math

from utils.prediction import load_model, model_path
from utils.logger import logger


def predict_score(model, student):

    features = list(model.feature_names_in_)

    score = float(model.predict(student[features])[0])

    if not math.isfinite(score):
        raise ValueError("Invalid predicted score.")

    return score


def reset_changes():

    if "prediction_input" not in st.session_state:
        return

    student = st.session_state["prediction_input"].iloc[0]

    st.session_state["whatif_hours"] = int(
        student["Hours_Studied"]
    )

    st.session_state["whatif_attendance"] = int(
        student["Attendance"]
    )

    st.session_state["whatif_tutoring"] = int(
        student["Tutoring_Sessions"]
    )

    st.session_state["whatif_sleep"] = int(
        student["Sleep_Hours"]
    )

    st.session_state["whatif_motivation"] = (
        student["Motivation_Level"]
    )


def initialize_scenario(original):

    student_key = original.to_json()

    keys = [
        "whatif_hours",
        "whatif_attendance",
        "whatif_tutoring",
        "whatif_sleep",
        "whatif_motivation"
    ]

    new_student = (
        st.session_state.get("whatif_student")
        != student_key
    )

    missing_values = any(
        key not in st.session_state for key in keys
    )

    if new_student or missing_values:

        reset_changes()

        st.session_state["whatif_student"] = student_key


def show_comparison(original, modified):

    difference = modified - original

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Original Score",
        f"{original:.2f}"
    )

    col2.metric(
        "Modified Score",
        f"{modified:.2f}"
    )

    col3.metric(
        "Score Difference",
        f"{difference:+.2f}" if abs(difference) >= 0.005
        else "0.00"
    )

    if difference > 0.005:

        st.success(
            f"The modified scenario predicts "
            f"{difference:.2f} additional marks."
        )

    elif difference < -0.005:

        st.warning(
            f"The modified scenario predicts "
            f"{abs(difference):.2f} fewer marks."
        )

    else:

        st.info("No significant change in predicted score.")

    comparison = pd.DataFrame({
        "Scenario": [
            "Original",
            "Modified"
        ],
        "Predicted Score": [
            original,
            modified
        ]
    })

    fig = px.bar(
        comparison,
        x="Scenario",
        y="Predicted Score",
        color="Scenario",
        text_auto=".2f",
        color_discrete_sequence=[
            "#94A3B8",
            "#2563EB"
        ]
    )

    fig.update_layout(
        showlegend=False,
        xaxis_title="",
        yaxis_title="Predicted Exam Score"
    )

    st.plotly_chart(fig)


def what_if_page():

    st.title("What-if Analysis")

    st.write(
        "Explore how changes in academic habits "
        "may affect predicted examination scores."
    )

    if not model_path.exists():

        st.error("Trained model not found.")
        return

    if "prediction_input" not in st.session_state:

        st.info(
            "Generate a student prediction first "
            "from the Prediction page."
        )

        return

    try:

        model = load_model(
            str(model_path),
            model_path.stat().st_mtime_ns
        )

        original = st.session_state[
            "prediction_input"
        ].copy()

        modified = original.copy()

        student = original.iloc[0]

        original_score = predict_score(
            model, original
        )

        initialize_scenario(original)

        st.subheader("Original Student Details")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Study Hours",
            int(student["Hours_Studied"])
        )

        col2.metric(
            "Attendance",
            f'{student["Attendance"]}%'
        )

        col3.metric(
            "Previous Score",
            student["Previous_Scores"]
        )

        st.divider()

        st.subheader("Modify Academic Factors")

        st.button(
            "Reset Changes",
            on_click=reset_changes
        )

        col1, col2 = st.columns(2)

        with col1:

            hours = st.slider(
                "Study Hours per Week",
                min_value=0,
                max_value=50,
                key="whatif_hours"
            )

            attendance = st.slider(
                "Attendance (%)",
                min_value=0,
                max_value=100,
                key="whatif_attendance"
            )

            tutoring = st.slider(
                "Tutoring Sessions",
                min_value=0,
                max_value=15,
                key="whatif_tutoring"
            )

        with col2:

            sleep = st.slider(
                "Sleep Hours per Night",
                min_value=0,
                max_value=12,
                key="whatif_sleep"
            )

            motivation = st.selectbox(
                "Motivation Level",
                ["Low", "Medium", "High"],
                key="whatif_motivation"
            )

        changes = {
            "Hours_Studied": hours,
            "Attendance": attendance,
            "Tutoring_Sessions": tutoring,
            "Sleep_Hours": sleep,
            "Motivation_Level": motivation
        }

        for feature, value in changes.items():

            modified[feature] = value

        modified_score = predict_score(
            model, modified
        )

        st.divider()

        st.subheader("Prediction Comparison")

        show_comparison(
            original_score,
            modified_score
        )

        st.subheader("Changes in Student Details")

        rows = []

        for feature, value in changes.items():

            rows.append({
                "Factor": feature.replace("_", " "),
                "Original": str(student[feature]),
                "Modified": str(value)
            })

        changes_table = pd.DataFrame(rows)

        st.dataframe(
            changes_table,
            hide_index=True
        )

        report = pd.DataFrame([
            {
                **original.iloc[0].to_dict(),
                "Scenario": "Original",
                "Predicted_Score": round(
                    original_score, 2
                )
            },
            {
                **modified.iloc[0].to_dict(),
                "Scenario": "Modified",
                "Predicted_Score": round(
                    modified_score, 2
                )
            }
        ])

        st.download_button(
            "Download Scenario Report",
            data=report.to_csv(index=False),
            file_name="what_if_analysis.csv",
            mime="text/csv"
        )

        if not (
            0 <= original_score <= 100
            and 0 <= modified_score <= 100
        ):

            st.warning(
                "A predicted score is outside "
                "the usual examination score range."
            )

        st.caption(
            "These results are model-based estimates. "
            "Changing a factor does not guarantee "
            "the predicted improvement."
        )

    except Exception:

        logger.exception("What-if analysis failed.")

        st.error(
            "Unable to complete the analysis. "
            "Please check the application logs."
        )
