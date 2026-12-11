
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from utils import visualization, prediction


# Download reports

def download_report(df, file_name, label):

    st.download_button(
        label=label,
        data=df.to_csv(index=False),
        file_name=file_name,
        mime="text/csv",
        use_container_width=True
    )


# Navigate between pages

def change_page(page):

    st.session_state["navigation"] = page


# Advanced feature cards

def show_advanced_features():

    st.divider()

    st.subheader("Advanced Predictive Analytics")

    st.write(
        "Explore academic scenarios, plan target scores "
        "and understand individual model predictions."
    )

    features = [
        {
            "title": "What-if Analysis",
            "description": (
                "Explore how changes in study hours, "
                "attendance, tutoring and other factors "
                "affect predicted examination scores."
            ),
            "page": "What-if Analysis"
        },
        {
            "title": "Target Score Planner",
            "description": (
                "Explore possible academic scenarios "
                "to achieve a desired examination score "
                "within selected constraints."
            ),
            "page": "Target Score Planner"
        },
        {
            "title": "Explainable AI",
            "description": (
                "Understand how individual student "
                "features contribute to predicted "
                "examination scores using SHAP."
            ),
            "page": "Prediction Explanation"
        }
    ]

    columns = st.columns(3)

    for column, feature in zip(columns, features):

        with column:

            st.markdown(
                f"""
<div class="feature-card">
    <h3>{feature["title"]}</h3>
    <p>{feature["description"]}</p>
</div>
""",
                unsafe_allow_html=True
            )

            st.button(
                "Explore Feature",
                key=f'home_{feature["page"]}',
                use_container_width=True,
                on_click=change_page,
                args=(feature["page"],)
            )

    if "prediction_input" not in st.session_state:

        st.info(
            "Generate a student prediction before "
            "using the advanced predictive analytics tools."
        )

        st.button(
            "Generate Student Prediction",
            key="home_prediction",
            type="primary",
            use_container_width=True,
            on_click=change_page,
            args=("Prediction",)
        )


# Home page

def home_page(df):

    st.subheader("Academic Performance Overview")

    total_students = len(df)

    average_score = df["Exam_Score"].mean()

    average_attendance = df["Attendance"].mean()

    pass_rate = (
        (df["Exam_Score"] >= 40).mean() * 100
    )

    highest_score = df["Exam_Score"].max()

    lowest_score = df["Exam_Score"].min()

    average_hours = df["Hours_Studied"].mean()

    at_risk_students = df[
        (df["Attendance"] < 75)
        & (df["Exam_Score"] < 60)
    ]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Students",
        f"{total_students:,}"
    )

    col2.metric(
        "Average Exam Score",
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
        f"{highest_score:g}"
    )

    col2.metric(
        "Lowest Score",
        f"{lowest_score:g}"
    )

    col3.metric(
        "Average Study Hours",
        f"{average_hours:.2f}"
    )

    col4.metric(
        "At-Risk Students",
        f"{len(at_risk_students):,}"
    )

    st.caption(
        "All metrics are calculated using the "
        "currently selected student records."
    )

    st.divider()

    st.subheader("Performance Distribution")

    col1, col2 = st.columns(2)

    with col1:

        st.plotly_chart(
            visualization.score_distribution(df),
            use_container_width=True
        )

    with col2:

        st.plotly_chart(
            visualization.performance_distribution(df),
            use_container_width=True
        )

    show_advanced_features()

    st.divider()

    st.subheader("Project Objectives")

    st.markdown("""
- Understand student academic performance.
- Explore relationships between learning factors and scores.
- Identify students who may require additional academic support.
- Estimate examination scores using machine learning.
- Explore alternative academic scenarios.
- Understand individual predictions using explainable AI.
""")


# Dataset page

def dataset_page(df):

    st.title("Student Dataset")

    st.write(
        "Explore student records, dataset statistics "
        "and data quality."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Records",
        f"{len(df):,}"
    )

    col2.metric(
        "Total Columns",
        len(df.columns)
    )

    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    st.divider()

    st.subheader("Dataset Preview")

    max_rows = min(100, len(df))

    rows = st.number_input(
        "Number of records to display",
        min_value=1,
        max_value=max_rows,
        value=min(10, max_rows),
        step=1
    )

    st.dataframe(
        df.head(int(rows)),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Dataset Information")

    information = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Unique Values": df.nunique().values
    })

    st.dataframe(
        information,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Descriptive Statistics")

    statistics = df.describe().round(2).T

    st.dataframe(
        statistics,
        use_container_width=True
    )

    st.divider()

    st.subheader("Missing Value Analysis")

    missing = df.isnull().sum()

    missing = missing[missing > 0]

    if missing.empty:

        st.success(
            "No missing values found in the selected dataset."
        )

    else:

        missing_df = missing.reset_index()

        missing_df.columns = [
            "Column",
            "Missing Values"
        ]

        st.dataframe(
            missing_df,
            hide_index=True,
            use_container_width=True
        )

    st.divider()

    download_report(
        df,
        "filtered_student_dataset.csv",
        "Download Student Dataset"
    )


# Performance analysis page

def performance_page(df):

    st.title("Student Performance Analysis")

    st.write(
        "Explore relationships between academic habits "
        "and examination performance."
    )

    st.subheader("Study Hours and Exam Scores")

    st.plotly_chart(
        visualization.study_hours_analysis(df),
        use_container_width=True
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Attendance Analysis")

        st.plotly_chart(
            visualization.attendance_analysis(df),
            use_container_width=True
        )

    with col2:

        st.subheader("Sleep Hours Analysis")

        st.plotly_chart(
            visualization.sleep_analysis(df),
            use_container_width=True
        )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Motivation Analysis")

        st.plotly_chart(
            visualization.motivation_analysis(df),
            use_container_width=True
        )

    with col2:

        st.subheader("Previous Exam Scores")

        st.plotly_chart(
            visualization.previous_score_analysis(df),
            use_container_width=True
        )

    st.divider()

    st.subheader("Overall Performance Distribution")

    col1, col2 = st.columns(2)

    with col1:

        st.plotly_chart(
            visualization.score_distribution(df),
            use_container_width=True
        )

    with col2:

        st.plotly_chart(
            visualization.performance_distribution(df),
            use_container_width=True
        )

    st.caption(
        "These charts describe observed relationships "
        "and do not establish causation."
    )


# Factor analysis page

def factor_page(df):

    st.title("Student Performance Factor Analysis")

    st.write(
        "Compare examination performance across "
        "different student characteristics."
    )

    factors = {
        "Motivation Level": "Motivation_Level",
        "Parental Involvement": "Parental_Involvement",
        "Access to Resources": "Access_to_Resources",
        "Extracurricular Activities": "Extracurricular_Activities",
        "Internet Access": "Internet_Access",
        "Family Income": "Family_Income",
        "Teacher Quality": "Teacher_Quality",
        "School Type": "School_Type",
        "Peer Influence": "Peer_Influence",
        "Learning Disabilities": "Learning_Disabilities",
        "Parental Education Level": "Parental_Education_Level",
        "Distance from Home": "Distance_from_Home",
        "Gender": "Gender"
    }

    selected_factor = st.selectbox(
        "Select a performance factor",
        list(factors.keys())
    )

    column = factors[selected_factor]

    summary = df.groupby(column).agg(
        Students=("Exam_Score", "count"),
        Average_Score=("Exam_Score", "mean"),
        Minimum_Score=("Exam_Score", "min"),
        Maximum_Score=("Exam_Score", "max")
    ).reset_index()

    summary = summary.sort_values(
        "Average_Score",
        ascending=False
    )

    st.subheader(
        f"Average Exam Score by {selected_factor}"
    )

    st.plotly_chart(
        visualization.category_analysis(df, column),
        use_container_width=True
    )

    st.divider()

    st.subheader("Category Comparison")

    for _, row in summary.iterrows():

        col1, col2 = st.columns([4, 1])

        average = float(row["Average_Score"])

        with col1:

            st.write(str(row[column]))

            st.progress(
                min(max(average / 100, 0.0), 1.0)
            )

        with col2:

            st.write(f"{average:.2f}")

    st.divider()

    st.subheader("Detailed Factor Summary")

    display_summary = summary.rename(columns={
        column: selected_factor,
        "Average_Score": "Average Score",
        "Minimum_Score": "Minimum Score",
        "Maximum_Score": "Maximum Score"
    })

    st.dataframe(
        display_summary.round(2),
        use_container_width=True,
        hide_index=True
    )

    download_report(
        display_summary,
        f"{column.lower()}_analysis.csv",
        "Download Factor Analysis"
    )

    st.caption(
        "Differences between groups are descriptive. "
        "They should not be interpreted as causal effects "
        "or used to make decisions about individual students."
    )


# Correlation analysis page

def correlation_page(df):

    st.title("Correlation Analysis")

    st.write(
        "Explore statistical relationships between "
        "numerical student features."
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

    numeric_data = df[numeric_columns]

    correlation = numeric_data.corr()

    st.subheader("Correlation Heatmap")

    st.plotly_chart(
        visualization.correlation_heatmap(numeric_data),
        use_container_width=True
    )

    st.divider()

    st.subheader("Correlation with Exam Score")

    score_correlation = correlation[
        "Exam_Score"
    ].drop("Exam_Score").dropna()

    score_correlation = score_correlation.sort_values(
        key=lambda values: values.abs(),
        ascending=False
    )

    if score_correlation.empty:

        st.warning(
            "Not enough variation in the selected records "
            "to calculate meaningful correlations."
        )

    else:

        correlation_df = score_correlation.reset_index()

        correlation_df.columns = [
            "Feature",
            "Correlation"
        ]

        correlation_df["Feature"] = (
            correlation_df["Feature"]
            .str.replace("_", " ")
        )

        correlation_df["Relationship"] = np.where(
            correlation_df["Correlation"] >= 0,
            "Positive",
            "Negative"
        )

        fig = px.bar(
            correlation_df,
            x="Correlation",
            y="Feature",
            orientation="h",
            color="Relationship",
            text_auto=".3f",
            color_discrete_map={
                "Positive": "#2563EB",
                "Negative": "#DC2626"
            }
        )

        fig.update_layout(
            xaxis_range=[-1, 1],
            yaxis_title="",
            height=400,
            legend_title=""
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        strongest_feature = (
            score_correlation.index[0]
            .replace("_", " ")
        )

        strongest_value = score_correlation.iloc[0]

        st.info(
            f"Strongest absolute correlation with "
            f"Exam Score: {strongest_feature} "
            f"({strongest_value:.3f})"
        )

    st.divider()

    st.subheader("Correlation Matrix")

    st.dataframe(
        correlation.round(3),
        use_container_width=True
    )

    download_report(
        correlation.reset_index().rename(
            columns={"index": "Feature"}
        ),
        "correlation_analysis.csv",
        "Download Correlation Report"
    )

    st.caption(
        "Correlation measures statistical association. "
        "It does not establish a cause-and-effect relationship."
    )


# Academic risk analysis page

def risk_page(df):

    st.title("Academic Risk Analysis")

    st.write(
        "Explore student records that may require "
        "additional academic support."
    )

    st.subheader("Risk Thresholds")

    col1, col2 = st.columns(2)

    with col1:

        attendance_threshold = st.slider(
            "Attendance Threshold (%)",
            min_value=0,
            max_value=100,
            value=75,
            key="risk_attendance"
        )

    with col2:

        score_threshold = st.slider(
            "Exam Score Threshold",
            min_value=0,
            max_value=100,
            value=60,
            key="risk_score"
        )

    at_risk = df[
        (df["Attendance"] < attendance_threshold)
        & (df["Exam_Score"] < score_threshold)
    ].copy()

    total_students = len(df)

    risk_count = len(at_risk)

    remaining_students = total_students - risk_count

    risk_percentage = (
        risk_count / total_students * 100
        if total_students > 0 else 0
    )

    st.caption(
        "A record is flagged only when both attendance "
        "and examination score are below their "
        "selected thresholds."
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Students",
        f"{total_students:,}"
    )

    col2.metric(
        "Flagged Students",
        f"{risk_count:,}"
    )

    col3.metric(
        "Not Flagged",
        f"{remaining_students:,}"
    )

    col4.metric(
        "Flagged Percentage",
        f"{risk_percentage:.2f}%"
    )

    st.divider()

    st.subheader("Academic Risk Distribution")

    risk_summary = pd.DataFrame({
        "Category": [
            "Flagged",
            "Not Flagged"
        ],
        "Students": [
            risk_count,
            remaining_students
        ]
    })

    fig = px.pie(
        risk_summary,
        names="Category",
        values="Students",
        hole=0.45,
        color="Category",
        color_discrete_map={
            "Flagged": "#DC2626",
            "Not Flagged": "#2563EB"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    st.subheader("Flagged Student Records")

    if at_risk.empty:

        st.success(
            "No student records match the selected "
            "academic risk conditions."
        )

    else:

        display_columns = [
            "Hours_Studied",
            "Attendance",
            "Previous_Scores",
            "Exam_Score",
            "Motivation_Level",
            "Tutoring_Sessions",
            "Performance_Level"
        ]

        at_risk = at_risk.sort_values(
            ["Exam_Score", "Attendance"]
        )

        st.dataframe(
            at_risk[display_columns],
            use_container_width=True,
            hide_index=True
        )

        download_report(
            at_risk,
            "academic_risk_report.csv",
            "Download Academic Risk Report"
        )

    st.divider()

    st.subheader("General Academic Support Suggestions")

    st.markdown("""
- Encourage regular attendance.
- Maintain a consistent study schedule.
- Provide additional learning resources.
- Encourage revision and practice.
- Offer appropriate tutoring and academic support.
""")

    st.caption(
        "Academic risk flags are based on project-defined "
        "thresholds, not a validated risk prediction model. "
        "They should not be used for consequential "
        "educational decisions."
    )


# Student prediction page

def prediction_page():

    prediction.prediction_page()


# Model evaluation page

def model_evaluation_page():

    prediction.model_evaluation()


# About page

def about_page():

    st.title("About the Project")

    st.subheader("Project Overview")

    st.write(
        "The Student Performance Analytics and Academic "
        "Decision Support System is designed to explore "
        "student academic data, estimate examination "
        "scores and understand factors associated with "
        "academic performance."
    )

    st.write(
        "The application combines data analysis, machine "
        "learning, scenario exploration and explainable AI "
        "within a single interactive dashboard."
    )

    st.divider()

    st.subheader("Project Objectives")

    st.markdown("""
- Analyze student academic performance.
- Explore relationships between student factors and scores.
- Identify records that may require academic support.
- Predict examination scores using machine learning.
- Explore alternative academic scenarios.
- Evaluate possible paths to a target score.
- Explain individual model predictions.
""")

    st.divider()

    st.subheader("Key Features")

    features = pd.DataFrame({
        "Feature": [
            "Interactive Dashboard",
            "Dataset Management",
            "Performance Analysis",
            "Factor Analysis",
            "Correlation Analysis",
            "Academic Risk Analysis",
            "Student Prediction",
            "What-if Analysis",
            "Target Score Planner",
            "Explainable AI",
            "Model Evaluation",
            "Report Generation"
        ],
        "Description": [
            "Academic performance overview and metrics",
            "CSV upload, validation and dynamic filtering",
            "Exploration of academic performance patterns",
            "Comparison of different student characteristics",
            "Statistical relationships between numerical features",
            "Threshold-based academic risk identification",
            "Machine learning based exam score estimation",
            "Exploration of alternative academic scenarios",
            "Constraint-based target score planning",
            "Individual prediction explanations using SHAP",
            "Model comparison and regression evaluation",
            "Downloadable analytical and prediction reports"
        ]
    })

    st.dataframe(
        features,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Original Records", "6,607")

    col2.metric("Input Features", "19")

    col3.metric("Target Variables", "1")

    st.write(
        "The dataset contains academic, personal, "
        "family and learning environment factors "
        "associated with student performance."
    )

    st.write("Target Variable: Exam_Score")

    st.markdown(
        "[Student Performance Factors Dataset]"
        "(https://www.kaggle.com/datasets/"
        "lainguyn123/student-performance-factors)"
    )

    st.divider()

    st.subheader("Machine Learning Models")

    st.markdown("""
- Linear Regression
- Ridge Regression
- Decision Tree Regression
- Random Forest Regression
- Gradient Boosting Regression
""")

    st.write(
        "The models are compared using five-fold "
        "cross-validation. The model with the lowest "
        "cross-validation RMSE is selected."
    )

    st.subheader("Evaluation Metrics")

    st.markdown("""
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared Score (R²)
""")

    st.divider()

    st.subheader("Advanced Predictive Analytics")

    st.markdown("""
**What-if Analysis**

Explore changes in academic factors while keeping
other student characteristics unchanged.

**Target Score Planner**

Evaluate possible academic scenarios within selected
constraints to explore a desired examination score.

**Explainable AI using SHAP**

Understand how individual features contribute to
the predicted examination score relative to a
background reference.
""")

    st.divider()

    st.subheader("Technologies Used")

    technologies = pd.DataFrame({
        "Technology": [
            "Python",
            "Pandas",
            "NumPy",
            "Matplotlib",
            "Seaborn",
            "Plotly",
            "Scikit-learn",
            "SHAP",
            "Streamlit",
            "Joblib",
            "HTML and CSS"
        ],
        "Purpose": [
            "Application development",
            "Data manipulation and analysis",
            "Numerical calculations",
            "Data visualization",
            "Statistical visualization",
            "Interactive charts",
            "Machine learning",
            "Prediction explainability",
            "Interactive web application",
            "Model storage and loading",
            "Interface styling"
        ]
    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Project Limitations")

    st.markdown("""
- Predictions are estimates, not guaranteed examination results.
- Model accuracy depends on the training dataset.
- Correlation does not establish causation.
- The model may underestimate unusually high examination scores.
- Target planning depends on the selected constraints.
- The planner's effort score is a project-defined heuristic.
- SHAP explanations depend on the selected background sample.
- SHAP contributions do not represent causal effects.
- Academic risk thresholds are project-defined.
- Uploaded datasets do not automatically retrain the model.
- Model fairness has not been independently evaluated.
- The application is intended for learning and demonstration, not consequential academic decisions.
""")

    st.divider()

    st.caption("Version 3.0")
