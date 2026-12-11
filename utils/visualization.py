import plotly.express as px
def score_distribution(df):
    fig = px.histogram(
        df,
        x="Exam_Score",
        nbins=25,
        title="Distribution of Exam Scores",
        color_discrete_sequence=["steelblue"]
    )

    return fig
def study_hours_analysis(df):
    fig = px.scatter(
        df,
        x="Hours_Studied",
        y="Exam_Score",
        color="Performance_Level",
        title="Study Hours vs Exam Score",
        hover_data=["Attendance", "Previous_Scores"],
        opacity=0.6
    )

    return fig
def attendance_analysis(df):
    average_scores = df.groupby(
        "Attendance_Level"
    )["Exam_Score"].mean().reset_index()

    fig = px.bar(
        average_scores,
        x="Attendance_Level",
        y="Exam_Score",
        color="Attendance_Level",
        title="Attendance vs Average Exam Score",
        category_orders={
            "Attendance_Level": ["Low", "Moderate", "High"]
        }
    )

    return fig

def performance_distribution(df):
    performance = df["Performance_Level"].value_counts().reset_index()

    performance.columns = ["Performance", "Students"]

    fig = px.pie(
        performance,
        names="Performance",
        values="Students",
        title="Student Performance Distribution",
        hole=0.4
    )

    return fig

def sleep_analysis(df):
    sleep_scores = df.groupby(
        "Sleep_Hours"
    )["Exam_Score"].mean().reset_index()

    fig = px.line(
        sleep_scores,
        x="Sleep_Hours",
        y="Exam_Score",
        markers=True,
        title="Sleep Hours vs Average Exam Score"
    )

    return fig

def motivation_analysis(df):
    fig = px.box(
        df,
        x="Motivation_Level",
        y="Exam_Score",
        color="Motivation_Level",
        title="Motivation Level vs Exam Score",
        category_orders={
            "Motivation_Level": ["Low", "Medium", "High"]
        }
    )

    return fig

def previous_score_analysis(df):
    fig = px.scatter(
        df,
        x="Previous_Scores",
        y="Exam_Score",
        color="Performance_Level",
        title="Previous Scores vs Current Exam Score",
        opacity=0.6
    )

    return fig

def correlation_heatmap(df):
    numeric_data = df.select_dtypes(include="number")

    correlation = numeric_data.corr()

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Correlation Between Numerical Features"
    )

    return fig

def category_analysis(df, column):
    average_scores = df.groupby(
        column
    )["Exam_Score"].mean().reset_index()

    name = column.replace("_", " ")

    fig = px.bar(
        average_scores,
        x=column,
        y="Exam_Score",
        color=column,
        title=f"{name} vs Average Exam Score"
    )

    return fig