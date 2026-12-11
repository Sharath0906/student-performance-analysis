
import streamlit as st

from utils import visualization as vis
from utils import prediction


# Home page
def home_page(df):

    st.title("Performance Overview")

    st.write(
        "Explore student academic performance and "
        "factors associated with examination scores."
    )

    average_score = df["Exam_Score"].mean()

    average_attendance = df["Attendance"].mean()

    pass_rate = (df["Result"] == "Pass").mean() * 100

    at_risk = df[
        (df["Attendance"] < 75) &
        (df["Exam_Score"] < 60)
    ]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Students",
        f"{len(df):,}"
    )

    col2.metric(
        "Average Score",
        f"{average_score:.2f}"
    )

    col3.metric(
        "Average Attendance",
        f"{average_attendance:.2f}%"
    )

    col4.metric(
        "Pass Rate",
        f"{pass_rate:.2f}%"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Highest Score",
        df["Exam_Score"].max()
    )

    col2.metric(
        "Lowest Score",
        df["Exam_Score"].min()
    )

    col3.metric(
        "Average Study Hours",
        round(df["Hours_Studied"].mean(), 2)
    )

    col4.metric(
        "Students Flagged",
        len(at_risk)
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.plotly_chart(
            vis.score_distribution(df)
        )

    with col2:

        st.plotly_chart(
            vis.performance_distribution(df)
        )

    st.subheader("Project Objectives")

    st.markdown("""
    - Understand student academic performance.
    - Analyze attendance and study habits.
    - Explore factors associated with examination scores.
    - Identify students requiring academic support.
    - Predict examination scores using machine learning.
    - Provide rule-based academic improvement suggestions.
    """)


# Dataset page
def dataset_page(df):

    st.title("Student Dataset")

    st.write(
        "Explore the selected dataset, statistical summaries "
        "and data quality information."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Records",
        f"{len(df):,}"
    )

    col2.metric(
        "Columns",
        len(df.columns)
    )

    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    col4.metric(
        "Duplicates",
        int(df.duplicated().sum())
    )

    st.divider()

    st.subheader("Dataset Preview")

    rows = st.slider(
        "Number of records to display",
        min_value=5,
        max_value=100,
        value=10
    )

    st.dataframe(df.head(rows))

    st.subheader("Statistical Summary")

    st.dataframe(df.describe().round(2))

    st.subheader("Missing Values")

    missing_values = df.isnull().sum()

    st.dataframe(
        missing_values.rename("Missing Values")
    )

    st.download_button(
        "Download Filtered Dataset",
        data=df.to_csv(index=False),
        file_name="filtered_students.csv",
        mime="text/csv"
    )


# Performance analysis page
def performance_page(df):

    st.title("Student Performance Analysis")

    st.write(
        "Explore academic factors associated with "
        "student performance."
    )

    st.subheader("Academic Factors")

    col1, col2 = st.columns(2)

    with col1:

        st.plotly_chart(
            vis.study_hours_analysis(df)
        )

    with col2:

        st.plotly_chart(
            vis.attendance_analysis(df)
        )

    col1, col2 = st.columns(2)

    with col1:

        st.plotly_chart(
            vis.sleep_analysis(df)
        )

    with col2:

        st.plotly_chart(
            vis.motivation_analysis(df)
        )

    st.plotly_chart(
        vis.previous_score_analysis(df)
    )

    st.divider()

    st.subheader("Performance Distribution")

    col1, col2 = st.columns(2)

    with col1:

        st.plotly_chart(
            vis.score_distribution(df)
        )

    with col2:

        st.plotly_chart(
            vis.performance_distribution(df)
        )


# Factor analysis page
def factor_page(df):

    st.title("Factors Associated with Performance")

    st.write(
        "Compare average examination scores across different "
        "student characteristics and learning conditions."
    )

    factors = [
        "Family_Income",
        "Teacher_Quality",
        "Internet_Access",
        "School_Type",
        "Parental_Involvement",
        "Access_to_Resources",
        "Extracurricular_Activities",
        "Peer_Influence",
        "Gender",
        "Motivation_Level",
        "Physical_Activity",
        "Learning_Disabilities",
        "Parental_Education_Level",
        "Distance_from_Home"
    ]

    factor = st.selectbox(
        "Select a factor",
        factors,
        format_func=lambda x: x.replace("_", " ")
    )

    average_scores = df.groupby(factor)["Exam_Score"].mean()

    average_scores = average_scores.dropna()

    order = ["Low", "Medium", "High"]

    if all(category in order for category in average_scores.index):

        available = [
            category for category in order
            if category in average_scores.index
        ]

        average_scores = average_scores.reindex(available)

    st.subheader("Average Exam Scores")

    if average_scores.empty:

        st.warning("No data is available for the selected factor.")

        return

    # Horizontal progress bars
    for category, score in average_scores.items():

        col1, col2 = st.columns([9, 1])

        col1.write(str(category))

        col2.write(f"**{score:.2f}**")

        progress = min(
            max(float(score) / 100, 0.0),
            1.0
        )

        st.progress(progress)

    st.divider()

    st.subheader("Visual Comparison")

    st.plotly_chart(
        vis.category_analysis(df, factor)
    )

    st.subheader("Detailed Summary")

    summary = df.groupby(factor)["Exam_Score"].agg(
        ["count", "mean", "min", "max"]
    )

    summary.columns = [
        "Students",
        "Average Score",
        "Minimum Score",
        "Maximum Score"
    ]

    st.dataframe(summary.round(2))

    st.download_button(
        "Download Factor Analysis",
        data=summary.to_csv(),
        file_name=f"{factor.lower()}_analysis.csv",
        mime="text/csv"
    )


# Correlation analysis page
def correlation_page(df):

    st.title("Correlation Analysis")

    st.write(
        "Correlation measures the strength and direction "
        "of the linear relationship between numerical attributes."
    )

    if len(df) < 2:

        st.warning(
            "At least two records are required "
            "for correlation analysis."
        )

        return

    numeric_data = df.select_dtypes(include="number")

    correlation = numeric_data.corr()

    st.subheader("Correlation Heatmap")

    st.plotly_chart(
        vis.correlation_heatmap(df)
    )

    scores = correlation["Exam_Score"].drop("Exam_Score")

    scores = scores.dropna().sort_values(ascending=False)

    st.subheader("Correlation with Exam Score")

    if scores.empty:

        st.warning(
            "Not enough variation in the selected records "
            "to calculate meaningful correlations."
        )

    else:

        st.bar_chart(scores)

        st.dataframe(
            scores.round(3).rename("Correlation")
        )

        strongest_factor = scores.abs().idxmax()

        strongest_value = scores[strongest_factor]

        col1, col2 = st.columns(2)

        col1.metric(
            "Strongest Linear Relationship",
            strongest_factor.replace("_", " ")
        )

        col2.metric(
            "Correlation Value",
            round(strongest_value, 3)
        )

    st.info(
        "Correlation does not necessarily imply causation."
    )

    st.download_button(
        "Download Correlation Report",
        data=correlation.to_csv(),
        file_name="correlation.csv",
        mime="text/csv"
    )


# Academic risk analysis page
def risk_page(df):

    st.title("Academic Risk Analysis")

    st.write(
        "Identify student records that may require "
        "additional academic support."
    )

    st.subheader("Risk Criteria")

    col1, col2 = st.columns(2)

    with col1:

        attendance_limit = st.slider(
            "Attendance Threshold (%)",
            min_value=0,
            max_value=100,
            value=75
        )

    with col2:

        score_limit = st.slider(
            "Exam Score Threshold",
            min_value=0,
            max_value=100,
            value=60
        )

    at_risk = df[
        (df["Attendance"] < attendance_limit) &
        (df["Exam_Score"] < score_limit)
    ]

    total_students = len(df)

    risk_students = len(at_risk)

    risk_percentage = (
        risk_students / total_students * 100
        if total_students > 0 else 0
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Students",
        f"{total_students:,}"
    )

    col2.metric(
        "Students Flagged",
        f"{risk_students:,}"
    )

    col3.metric(
        "Risk Percentage",
        f"{risk_percentage:.2f}%"
    )

    st.subheader("Academic Risk Distribution")

    st.write(
        f"Students Flagged: {risk_students}"
    )

    st.progress(risk_percentage / 100)

    st.divider()

    st.subheader("Students Requiring Academic Support")

    columns = [
        "Hours_Studied",
        "Attendance",
        "Previous_Scores",
        "Motivation_Level",
        "Exam_Score",
        "Performance_Level"
    ]

    if at_risk.empty:

        st.success(
            "No students match the selected risk criteria."
        )

    else:

        st.warning(
            f"{risk_students} student records match "
            "the selected risk criteria."
        )

        st.dataframe(at_risk[columns])

    st.caption(
        "This analysis uses rule-based thresholds and is not "
        "a validated academic risk prediction."
    )

    st.download_button(
        "Download Risk Report",
        data=at_risk.to_csv(index=False),
        file_name="at_risk_students.csv",
        mime="text/csv"
    )


# Machine learning prediction page
def prediction_page():

    prediction.prediction_page()


# About page
def about_page():

    st.title("About the Project")

    st.subheader(
        "Student Performance Analysis and Prediction System"
    )

    st.write(
        "This project analyzes student academic performance "
        "and explores relationships between examination scores "
        "and academic, personal and environmental factors. "
        "It also uses machine learning to estimate exam scores."
    )

    st.subheader("Project Objectives")

    st.markdown("""
    - Analyze student academic performance.
    - Identify factors associated with examination scores.
    - Visualize data through interactive dashboards.
    - Identify students who may require academic support.
    - Predict examination scores using machine learning.
    - Compare and evaluate regression algorithms.
    """)

    st.subheader("Project Features")

    st.markdown("""
    - Data cleaning and preprocessing
    - Exploratory Data Analysis
    - Interactive data visualization
    - Dynamic dashboard filters
    - CSV dataset uploading
    - Statistical and correlation analysis
    - Academic risk identification
    - Downloadable analysis reports
    - Machine learning prediction
    - Regression model comparison
    - Model evaluation and error analysis
    - Academic improvement suggestions
    - Downloadable prediction reports
    - Professional dashboard interface
    - Error handling and application logging
    - Dataset and model caching
    """)

    st.subheader("Machine Learning Algorithms")

    st.markdown("""
    - Linear Regression
    - Ridge Regression
    - Decision Tree Regressor
    - Random Forest Regressor
    - Gradient Boosting Regressor
    """)

    st.subheader("Model Evaluation Metrics")

    st.markdown("""
    - Mean Absolute Error (MAE)
    - Mean Squared Error (MSE)
    - Root Mean Squared Error (RMSE)
    - R-Squared Score
    """)

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Seaborn
    - Plotly
    - Streamlit
    - Scikit-learn
    - Joblib
    - HTML and CSS
    """)

    st.subheader("Dataset Source")

    st.markdown(
        "[Student Performance Factors - Kaggle]"
        "(https://www.kaggle.com/datasets/lainguyn123/"
        "student-performance-factors)"
    )

    st.subheader("Project Limitations")

    st.markdown("""
    - Predictions are estimates, not guaranteed exam results.
    - Model performance depends on the training dataset.
    - Correlation does not establish causation.
    - Academic suggestions are based on predefined rules.
    - Grading and risk thresholds are project assumptions.
    - Uploaded datasets do not automatically retrain the model.
    - Model fairness and real-world reliability require evaluation.
    - The application is intended for educational purposes.
    """)

    st.subheader("Developer")

    st.write("Name: Sharath")

    st.write(
        "Branch: Computer Science and Engineering (Data Science)"
    )

    st.divider()

    st.caption(
        "Student Performance Analysis and Prediction System "
        "| Version 2.0"
    )
