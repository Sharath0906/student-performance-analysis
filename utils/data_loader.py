
import pandas as pd


def prepare_data(df):

    df = df.copy()

    df.columns = df.columns.str.strip()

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
        "Exam_Score"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing columns: " + ", ".join(missing_columns)
        )

    df = df[required_columns].copy()

    numeric_columns = [
        "Hours_Studied",
        "Attendance",
        "Sleep_Hours",
        "Previous_Scores",
        "Tutoring_Sessions",
        "Physical_Activity",
        "Exam_Score"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Exam_Score"])

    if df.empty:
        raise ValueError("No valid student records found.")

    for col in df.columns:

        if col in numeric_columns:
            median = df[col].median()

            if pd.isna(median):
                raise ValueError(f"No valid values in {col}")

            df[col] = df[col].fillna(median)

        else:
            df[col] = df[col].astype("string").str.strip()
            df[col] = df[col].replace("", pd.NA)

            mode = df[col].mode()

            if not mode.empty:
                df[col] = df[col].fillna(mode.iloc[0])
            else:
                df[col] = df[col].fillna("Unknown")

    df = df[
        df["Attendance"].between(0, 100) &
        df["Sleep_Hours"].between(0, 24) &
        (df["Hours_Studied"] >= 0) &
        (df["Exam_Score"] >= 0)
    ].copy()

    if df.empty:
        raise ValueError("No records passed data validation.")

    df["Performance_Level"] = df["Exam_Score"].apply(
        performance_level
    )

    df["Attendance_Level"] = df["Attendance"].apply(
        attendance_level
    )

    df["Result"] = df["Exam_Score"].apply(
        lambda score: "Pass" if score >= 40 else "Fail"
    )

    return df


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


def attendance_level(attendance):

    if attendance >= 90:
        return "High"
    elif attendance >= 75:
        return "Moderate"
    else:
        return "Low"
