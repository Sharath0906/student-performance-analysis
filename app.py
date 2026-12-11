
import streamlit as st
import pandas as pd
import numpy as np

from pathlib import Path
from io import BytesIO

from utils import dashboard, ui, prediction
from utils import what_if, target_planner, explainability
from utils.filters import apply_filters, reset_filters
from utils.data_loader import prepare_data
from utils.logger import logger


# Application configuration

st.set_page_config(
    page_title="Student Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Project paths

project_folder = Path(__file__).resolve().parent

dataset_path = (
    project_folder / "data" / "cleaned_students.csv"
)


# Load default dataset

@st.cache_data(max_entries=3)
def load_data(file_path, modified_time):

    return pd.read_csv(file_path)


# Load uploaded dataset

@st.cache_data(max_entries=3)
def load_uploaded_data(file_content):

    df = pd.read_csv(BytesIO(file_content))

    return prepare_data(df)


# Validate student dataset

def validate_dataset(df):

    required_columns = [
        "Hours_Studied",
        "Attendance",
        "Parental_Involvement",
        "Access_to_Resources",
        "Extracurricular_Activities",
        "Sleep_Hours",
        "Previous_Scores",
        "Motivation_Level",
        "Internet_Access",
        "Tutoring_Sessions",
        "Family_Income",
        "Teacher_Quality",
        "School_Type",
        "Peer_Influence",
        "Physical_Activity",
        "Learning_Disabilities",
        "Parental_Education_Level",
        "Distance_from_Home",
        "Gender",
        "Exam_Score",
        "Performance_Level",
        "Attendance_Level",
        "Result"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            "Missing columns: "
            + ", ".join(missing_columns)
        )

    if df.empty:

        raise ValueError(
            "The dataset contains no records."
        )

    numeric_columns = [
        "Hours_Studied",
        "Attendance",
        "Sleep_Hours",
        "Previous_Scores",
        "Tutoring_Sessions",
        "Physical_Activity",
        "Exam_Score"
    ]

    for column in numeric_columns:

        if not pd.api.types.is_numeric_dtype(df[column]):

            raise ValueError(
                f"{column} must contain numerical values."
            )

        if df[column].isnull().any():

            raise ValueError(
                f"{column} contains missing values."
            )

        if not np.isfinite(
            df[column].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                f"{column} contains invalid numerical values."
            )

    if not df["Attendance"].between(0, 100).all():

        raise ValueError(
            "Attendance must be between 0 and 100."
        )

    if (df["Hours_Studied"] < 0).any():

        raise ValueError(
            "Study hours cannot be negative."
        )

    if not df["Sleep_Hours"].between(0, 24).all():

        raise ValueError(
            "Sleep hours must be between 0 and 24."
        )

    # Validate examination scores

    if not df["Exam_Score"].between(0, 100).all():

        raise ValueError(
        "Examination scores must be between 0 and 100."
    )

    return df


# Reset dataset and filters

def reset_dataset():

    reset_filters()

    st.session_state.pop("uploaded_data", None)

    st.session_state.pop("uploaded_content", None)


# Select default or uploaded dataset

def get_dataset():

    st.sidebar.subheader("Dataset")

    uploaded_file = st.sidebar.file_uploader(
        "Upload Student Dataset",
        type=["csv"],
        key="student_csv",
        on_change=reset_dataset,
        help=(
            "Upload a CSV file containing "
            "the original student dataset columns."
        )
    )

    try:

        if uploaded_file is not None:

            file_content = uploaded_file.getvalue()

            if (
                "uploaded_data" not in st.session_state
                or st.session_state.get("uploaded_content")
                != file_content
            ):

                df = load_uploaded_data(file_content)

                df = validate_dataset(df)

                st.session_state["uploaded_data"] = df

                st.session_state["uploaded_content"] = (
                    file_content
                )

                logger.info(
                    "Custom dataset loaded successfully."
                )

            else:

                df = st.session_state["uploaded_data"]

            st.sidebar.success(
                "Custom dataset loaded"
            )

            st.sidebar.caption(
                "Uploaded data is used for analysis only. "
                "The trained model remains unchanged."
            )

        else:

            if not dataset_path.exists():

                st.error(
                    "Default dataset not found."
                )

                st.write(
                    "Generate the cleaned dataset first."
                )

                st.code(
                    "python utils/preprocessing.py"
                )

                logger.warning(
                    "Default dataset file is missing."
                )

                st.stop()

            df = load_data(
                str(dataset_path),
                dataset_path.stat().st_mtime_ns
            )

            df = validate_dataset(df)

            st.sidebar.info(
                "Using default dataset"
            )

        return df

    except (
        ValueError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError
    ) as error:

        logger.warning(
            f"Dataset validation failed: {error}"
        )

        st.error(
            f"Invalid dataset: {error}"
        )

        st.stop()

    except Exception:

        logger.exception(
            "Dataset loading failed."
        )

        st.error(
            "Unable to load the dataset. "
            "Please check the file and try again."
        )

        st.stop()


# Data analytics pages

analytics_pages = {
    "Home": dashboard.home_page,
    "Dataset": dashboard.dataset_page,
    "Performance Analysis": dashboard.performance_page,
    "Factor Analysis": dashboard.factor_page,
    "Correlation Analysis": dashboard.correlation_page,
    "Academic Risk": dashboard.risk_page
}


# Prediction and project information pages

advanced_pages = {
    "Prediction": prediction.prediction_page,
    "What-if Analysis": what_if.what_if_page,
    "Target Score Planner": target_planner.target_planner_page,
    "Prediction Explanation": explainability.explanation_page,
    "Model Evaluation": dashboard.model_evaluation_page,
    "About": dashboard.about_page
}


# Display dataset selection summary

def show_filter_summary(df, filtered_df):

    total_students = len(df)

    selected_students = len(filtered_df)

    selected_percentage = (
        selected_students / total_students
        if total_students > 0 else 0
    )

    st.sidebar.divider()

    st.sidebar.metric(
        "Selected Students",
        f"{selected_students:,}"
    )

    st.sidebar.caption(
        f"Total records: {total_students:,}"
    )

    st.sidebar.progress(
        selected_percentage
    )

    st.sidebar.caption(
        f"{selected_percentage * 100:.1f}% "
        "of records selected"
    )


# Display data analytics pages

def show_analytics_page(page):

    df = get_dataset()

    st.sidebar.divider()

    filtered_df = apply_filters(df)

    show_filter_summary(
        df,
        filtered_df
    )

    ui.sidebar_footer()

    if filtered_df.empty:

        st.warning(
            "No students match the selected filters. "
            "Try changing or resetting the filters."
        )

        return

    if page == "Home":

        ui.show_header()

    analytics_pages[page](filtered_df)


# Display advanced pages

def show_advanced_page(page):

    ui.sidebar_footer()

    advanced_pages[page]()


# Main application

def main():

    ui.load_css()

    ui.sidebar_brand()

    st.sidebar.divider()

    page = ui.navigation_menu()

    st.sidebar.divider()

    if page in analytics_pages:

        show_analytics_page(page)

    elif page in advanced_pages:

        show_advanced_page(page)

    else:

        st.error(
            "The selected page is not available."
        )

        st.button(
            "Return to Home",
            on_click=ui.change_page,
            args=("Home",)
        )

    ui.show_footer()


# Start application

if __name__ == "__main__":

    try:

        main()

    except Exception:

        logger.exception(
            "Unexpected application error."
        )

        st.error(
            "An unexpected error occurred. "
            "Please check the application logs "
            "and try again."
        )
