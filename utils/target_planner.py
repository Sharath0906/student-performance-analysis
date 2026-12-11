
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from itertools import product

from utils.prediction import load_model, model_path
from utils.what_if import predict_score
from utils.logger import logger


def generate_scenarios(student, limits):

    hours = int(student["Hours_Studied"])
    attendance = int(student["Attendance"])
    tutoring = int(student["Tutoring_Sessions"])

    combinations = product(
        range(hours, limits["hours"] + 1),
        range(attendance, limits["attendance"] + 1),
        range(tutoring, limits["tutoring"] + 1)
    )

    scenarios = pd.DataFrame(
        combinations,
        columns=[
            "Hours_Studied",
            "Attendance",
            "Tutoring_Sessions"
        ]
    )

    for feature, value in student.items():

        if feature not in scenarios.columns:
            scenarios[feature] = value

    return scenarios


def evaluate_scenarios(model, scenarios, student):

    features = list(model.feature_names_in_)

    scenarios = scenarios.copy()

    predictions = model.predict(
        scenarios[features]
    )

    scenarios["Predicted_Score"] = predictions

    scenarios = scenarios[
        np.isfinite(scenarios["Predicted_Score"])
    ].copy()

    scenarios["Extra_Hours"] = (
        scenarios["Hours_Studied"]
        - student["Hours_Studied"]
    )

    scenarios["Extra_Attendance"] = (
        scenarios["Attendance"]
        - student["Attendance"]
    )

    scenarios["Extra_Tutoring"] = (
        scenarios["Tutoring_Sessions"]
        - student["Tutoring_Sessions"]
    )

    scenarios["Effort_Score"] = (
        scenarios["Extra_Hours"] / 50
        + scenarios["Extra_Attendance"] / 100
        + scenarios["Extra_Tutoring"] / 15
    )

    return scenarios


def find_best_scenarios(scenarios, target):

    suitable = scenarios[
        scenarios["Predicted_Score"] >= target
    ].copy()

    suitable["Target_Difference"] = (
        suitable["Predicted_Score"] - target
    )

    suitable = suitable.sort_values(
        by=[
            "Effort_Score",
            "Target_Difference"
        ]
    )

    return suitable.head(5)


def show_score_comparison(current, predicted, target):

    comparison = pd.DataFrame({
        "Category": [
            "Current Score",
            "Planned Score",
            "Target Score"
        ],
        "Score": [
            current,
            predicted,
            target
        ]
    })

    fig = px.bar(
        comparison,
        x="Category",
        y="Score",
        color="Category",
        text_auto=".2f",
        color_discrete_sequence=[
            "#94A3B8",
            "#2563EB",
            "#16A34A"
        ]
    )

    fig.update_layout(
        showlegend=False,
        xaxis_title="",
        yaxis_title="Exam Score"
    )

    st.plotly_chart(fig)


def show_plan(student, best):

    st.subheader("Suggested Academic Scenario")

    comparison = pd.DataFrame({
        "Academic Factor": [
            "Study Hours per Week",
            "Attendance (%)",
            "Tutoring Sessions"
        ],
        "Current": [
            student["Hours_Studied"],
            student["Attendance"],
            student["Tutoring_Sessions"]
        ],
        "Suggested": [
            best["Hours_Studied"],
            best["Attendance"],
            best["Tutoring_Sessions"]
        ]
    })

    comparison["Change"] = (
        comparison["Suggested"]
        - comparison["Current"]
    )

    st.dataframe(
        comparison,
        hide_index=True
    )

    extra_hours = int(best["Extra_Hours"])

    extra_attendance = int(
        best["Extra_Attendance"]
    )

    extra_tutoring = int(
        best["Extra_Tutoring"]
    )

    st.subheader("Suggested Changes")

    if extra_hours > 0:

        st.write(
            f"- Increase weekly study time "
            f"by {extra_hours} hours."
        )

    if extra_attendance > 0:

        st.write(
            f"- Increase attendance by "
            f"{extra_attendance} percentage points."
        )

    if extra_tutoring > 0:

        st.write(
            f"- Consider {extra_tutoring} "
            f"additional tutoring sessions."
        )

    if (
        extra_hours == 0
        and extra_attendance == 0
        and extra_tutoring == 0
    ):

        st.info(
            "No additional changes are needed "
            "for this scenario."
        )


def show_alternative_plans(plans):

    st.subheader("Alternative Scenarios")

    columns = [
        "Hours_Studied",
        "Attendance",
        "Tutoring_Sessions",
        "Predicted_Score",
        "Effort_Score"
    ]

    table = plans[columns].copy()

    table.columns = [
        "Study Hours",
        "Attendance (%)",
        "Tutoring Sessions",
        "Predicted Score",
        "Effort Score"
    ]

    st.dataframe(
        table.round(3),
        hide_index=True
    )

    st.caption(
        "Scenarios are ranked using a simple normalized "
        "change score. A lower effort score means "
        "smaller combined changes in the selected factors."
    )


def target_planner_page():

    st.title("Target Score Planner")

    st.write(
        "Set a target examination score and explore "
        "possible changes in academic habits."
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

        student = original.iloc[0]

        current_score = predict_score(
            model, original
        )

        st.subheader("Current Academic Status")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Current Predicted Score",
            f"{current_score:.2f}"
        )

        col2.metric(
            "Study Hours",
            int(student["Hours_Studied"])
        )

        col3.metric(
            "Attendance",
            f'{student["Attendance"]}%'
        )

        st.divider()

        target = st.slider(
            "Desired Examination Score",
            min_value=40,
            max_value=100,
            value=75,
            key="planner_target"
        )

        gap = max(0, target - current_score)

        col1, col2 = st.columns(2)

        col1.metric(
            "Target Score",
            target
        )

        col2.metric(
            "Score Gap",
            f"{gap:.2f}"
        )

        progress = min(
            max(current_score / target, 0.0),
            1.0
        )

        st.progress(progress)

        if current_score >= target:

            st.success(
                "Your current predicted score "
                "already meets the selected target."
            )

            return

        st.divider()

        st.subheader("Set Academic Constraints")

        st.write(
            "Choose the maximum changes that are "
            "practical for your academic routine."
        )

        current_hours = int(
            student["Hours_Studied"]
        )

        current_attendance = int(
            student["Attendance"]
        )

        current_tutoring = int(
            student["Tutoring_Sessions"]
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            max_hours = st.number_input(
                "Maximum Study Hours",
                min_value=current_hours,
                max_value=50,
                value=min(current_hours + 15, 50),
                step=1
            )

        with col2:

            max_attendance = st.number_input(
                "Maximum Attendance (%)",
                min_value=current_attendance,
                max_value=100,
                value=min(current_attendance + 15, 100),
                step=1
            )

        with col3:

            max_tutoring = st.number_input(
                "Maximum Tutoring Sessions",
                min_value=current_tutoring,
                max_value=15,
                value=min(current_tutoring + 3, 15),
                step=1
            )

        limits = {
            "hours": int(max_hours),
            "attendance": int(max_attendance),
            "tutoring": int(max_tutoring)
        }

        total_combinations = (
            (max_hours - current_hours + 1)
            * (max_attendance - current_attendance + 1)
            * (max_tutoring - current_tutoring + 1)
        )

        st.caption(
            f"Possible combinations: "
            f"{total_combinations:,}"
        )

        plan_key = (
            original.to_json(),
            model_path.stat().st_mtime_ns,
            target,
            limits["hours"],
            limits["attendance"],
            limits["tutoring"]
        )

        if st.button(
            "Generate Academic Plan",
            type="primary",
            use_container_width=True
        ):

            with st.spinner(
                "Evaluating possible academic scenarios..."
            ):

                scenarios = generate_scenarios(
                    student, limits
                )

                scenarios = evaluate_scenarios(
                    model, scenarios, student
                )

                st.session_state["planner_results"] = (
                    scenarios
                )

                st.session_state["planner_key"] = (
                    plan_key
                )

        if (
            "planner_results" not in st.session_state
            or st.session_state.get("planner_key") != plan_key
        ):

            st.info(
                "Click Generate Academic Plan "
                "to evaluate the selected constraints."
            )

            return

        scenarios = st.session_state[
            "planner_results"
        ]

        if scenarios.empty:

            st.warning("No valid predictions were generated.")
            return

        plans = find_best_scenarios(
            scenarios, target
        )

        st.divider()

        if not plans.empty:

            best = plans.iloc[0]

            predicted = float(
                best["Predicted_Score"]
            )

            st.success(
                "The target can be reached in the "
                "model within the selected constraints."
            )

            report = plans.copy()

        else:

            best = scenarios.sort_values(
                "Predicted_Score",
                ascending=False
            ).iloc[0]

            predicted = float(
                best["Predicted_Score"]
            )

            remaining_gap = target - predicted

            st.warning(
                "The target could not be reached "
                "within the selected constraints."
            )

            st.write(
                f"Highest predicted score: "
                f"**{predicted:.2f}**"
            )

            st.write(
                f"Remaining score gap: "
                f"**{remaining_gap:.2f} marks**"
            )

            report = pd.DataFrame([best])

        st.subheader("Plan Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Current Score",
            f"{current_score:.2f}"
        )

        col2.metric(
            "Planned Score",
            f"{predicted:.2f}"
        )

        col3.metric(
            "Estimated Change",
            f"{predicted - current_score:+.2f}"
        )

        show_score_comparison(
            current_score,
            predicted,
            target
        )

        show_plan(student, best)

        if not plans.empty:

            show_alternative_plans(plans)

        report["Original_Score"] = current_score
        report["Target_Score"] = target

        report["Estimated_Change"] = (
            report["Predicted_Score"]
            - current_score
        )

        report["Target_Met"] = (
            report["Predicted_Score"] >= target
        )

        st.download_button(
            "Download Academic Plan",
            data=report.to_csv(index=False),
            file_name="academic_plan.csv",
            mime="text/csv"
        )

        if predicted < 0 or predicted > 100:

            st.warning(
                "The model returned a score outside "
                "the usual examination score range."
            )

        st.caption(
            "These scenarios are based on model predictions, "
            "not guaranteed academic outcomes. The effort "
            "score is a project-defined ranking method."
        )

    except Exception:

        logger.exception("Target score planning failed.")

        st.error(
            "Unable to generate an academic plan. "
            "Please check the application logs."
        )
