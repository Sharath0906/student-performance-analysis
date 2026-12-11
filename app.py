
import streamlit as st
import pandas as pd
import numpy as np

from pathlib import Path
from io import BytesIO

from utils import dashboard, ui
from utils.filters import apply_filters, reset_filters
from utils.data_loader import prepare_data
from utils.logger import logger


# Page configuration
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


# Load and preprocess uploaded dataset
def load_uploaded_data(file_content):

    uploaded_df = pd.read_csv(
        BytesIO(file_content)
    )

    return prepare_data(uploaded_df)


# Validate dashboard dataset
def validate_dataset(df):

    required_columns = [
        "Hours_Studied",
        "Attendance",
        "Sleep_Hours",
        "Previous_Scores",
        "Tutoring_Sessions",
        "Physical_Activity",
        "Exam_Score",
        "Gender",
        "School_Type",
        "Motivation_Level",
        "Family_Income",
        "Teacher_Quality",
        "Internet_Access",
        "Parental_Involvement",
        "Access_to_Resources",
        "Extracurricular_Activities",
        "Peer_Influence",
        "Learning_Disabilities",
        "Parental_Education_Level",
        "Distance_from_Home",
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
            "Missing columns: " +
            ", ".join(missing_columns)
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

        if not np.isfinite(df[column].to_numpy(dtype=float)).all():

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

    return df


# Clear uploaded dataset and filters
def reset_dataset():

    reset_filters()

    st.session_state.pop("uploaded_data", None)

    st.session_state.pop("uploaded_content", None)


# Dataset selection
def get_dataset():

    st.sidebar.subheader("Dataset")

    uploaded_file = st.sidebar.file_uploader(
        "Upload Student Dataset",
        type=["csv"],
        key="student_csv",
        on_change=reset_dataset,
        help="Upload a CSV file with the original dataset columns."
    )

    try:

        if uploaded_file is not None:

            file_content = uploaded_file.getvalue()

            # Cache uploaded data within the current user session
            if (
                "uploaded_data" not in st.session_state or
                st.session_state.get("uploaded_content") != file_content
            ):

                df = load_uploaded_data(file_content)

                df = validate_dataset(df)

                st.session_state["uploaded_data"] = df

                st.session_state["uploaded_content"] = file_content

                logger.info("Custom dataset loaded successfully.")

            else:

                df = st.session_state["uploaded_data"]

            st.sidebar.success(
                "Custom dataset loaded"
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
            "Dataset validation or parsing failed."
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


# Navigation labels
pages = {
    "Home": "🏠 Home",
    "Dataset": "📁 Dataset",
    "Performance Analysis": "📊 Performance Analysis",
    "Factor Analysis": "📈 Factor Analysis",
    "Correlation Analysis": "🔗 Correlation Analysis",
    "Academic Risk": "⚠️ Academic Risk",
    "Prediction": "🤖 Prediction",
    "About": "ℹ️ About"
}


# Dashboard page functions
page_functions = {
    "Home": dashboard.home_page,
    "Dataset": dashboard.dataset_page,
    "Performance Analysis": dashboard.performance_page,
    "Factor Analysis": dashboard.factor_page,
    "Correlation Analysis": dashboard.correlation_page,
    "Academic Risk": dashboard.risk_page
}


# Main application
def main():

    # Load professional UI
    ui.load_css()

    ui.sidebar_brand()

    st.sidebar.divider()

    # Navigation
    page = st.sidebar.radio(
        "Navigation",
        options=list(pages.keys()),
        format_func=lambda name: pages[name],
        key="navigation"
    )

    st.sidebar.divider()

    # Prediction does not require the dashboard dataset
    if page == "Prediction":

        ui.sidebar_footer()

        dashboard.prediction_page()

    # About does not require the dashboard dataset
    elif page == "About":

        ui.sidebar_footer()

        dashboard.about_page()

    # Dashboard analysis pages
    else:

        df = get_dataset()

        st.sidebar.divider()

        filtered_df = apply_filters(df)

        st.sidebar.divider()

        st.sidebar.metric(
            "Selected Students",
            f"{len(filtered_df):,}"
        )

        st.sidebar.caption(
            f"Total records: {len(df):,}"
        )

        selected_percentage = (
            len(filtered_df) / len(df)
        )

        st.sidebar.progress(
            selected_percentage
        )

        st.sidebar.caption(
            f"{selected_percentage * 100:.1f}% of records selected"
        )

        ui.sidebar_footer()

        if filtered_df.empty:

            st.warning(
                "No students match the selected filters. "
                "Try changing or resetting the filters."
            )

        else:

            if page == "Home":

                ui.show_header()

            page_functions[page](filtered_df)

    ui.show_footer()


# Application entry point
if __name__ == "__main__":

    try:

        main()

    except Exception:

        logger.exception(
            "Unexpected application error."
        )

        st.error(
            "An unexpected error occurred. "
            "Please check the application logs and try again."
        )
