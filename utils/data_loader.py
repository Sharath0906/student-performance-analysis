
import pandas as pd
import numpy as np


# Required dataset columns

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


# Numerical columns

numeric_columns = [
    "Hours_Studied",
    "Attendance",
    "Sleep_Hours",
    "Previous_Scores",
    "Tutoring_Sessions",
    "Physical_Activity",
    "Exam_Score"
]


# Categorical columns

categorical_columns = [
    column for column in required_columns
    if column not in numeric_columns
]


# Check required columns

def validate_columns(df):

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    return df[required_columns].copy()


# Convert numerical columns

def convert_numeric_columns(df):

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        df[column] = df[column].replace(
            [np.inf, -np.inf],
            np.nan
        )

    return df


# Handle missing numerical values

def handle_numeric_missing(df):

    df = df.dropna(
        subset=["Exam_Score"]
    ).copy()

    if df.empty:

        raise ValueError(
            "No valid examination scores found."
        )

    for column in numeric_columns:

        if column == "Exam_Score":

            continue

        if df[column].isnull().any():

            median = df[column].median()

            if pd.isna(median):

                raise ValueError(
                    f"No valid numerical values in {column}."
                )

            df[column] = df[column].fillna(
                median
            )

    return df


# Handle missing categorical values

def handle_categorical_missing(df):

    for column in categorical_columns:

        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )

        df[column] = df[column].replace(
            "",
            pd.NA
        )

        mode = df[column].mode()

        if not mode.empty:

            df[column] = df[column].fillna(
                mode.iloc[0]
            )

        else:

            df[column] = df[column].fillna(
                "Unknown"
            )

    return df


# Correct examination scores

def correct_exam_scores(df):

    df["Exam_Score"] = df["Exam_Score"].clip(
        upper=100
    )

    return df


# Remove invalid numerical records

def remove_invalid_records(df):

    valid_records = (
        df["Attendance"].between(0, 100)
        & df["Sleep_Hours"].between(0, 24)
        & (df["Hours_Studied"] >= 0)
        & df["Exam_Score"].between(0, 100)
    )

    df = df.loc[valid_records].copy()

    if df.empty:

        raise ValueError(
            "No valid student records remain after cleaning."
        )

    return df


# Categorize academic performance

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


# Categorize attendance

def attendance_level(attendance):

    if attendance >= 90:

        return "High"

    elif attendance >= 75:

        return "Moderate"

    else:

        return "Low"


# Determine examination result

def exam_result(score):

    if score >= 40:

        return "Pass"

    else:

        return "Fail"


# Create additional analytical columns

def create_features(df):

    df["Performance_Level"] = df["Exam_Score"].apply(
        performance_level
    )

    df["Attendance_Level"] = df["Attendance"].apply(
        attendance_level
    )

    df["Result"] = df["Exam_Score"].apply(
        exam_result
    )

    return df


# Complete dataset preparation

def prepare_data(df):

    if not isinstance(df, pd.DataFrame):

        raise TypeError(
            "Input must be a Pandas DataFrame."
        )

    if df.empty:

        raise ValueError(
            "The uploaded dataset is empty."
        )

    df = df.copy()

    df.columns = df.columns.str.strip()

    df = validate_columns(df)

    df = convert_numeric_columns(df)

    df = handle_numeric_missing(df)

    df = handle_categorical_missing(df)

    df = correct_exam_scores(df)

    df = remove_invalid_records(df)

    df = create_features(df)

    df = df.reset_index(drop=True)

    return df
