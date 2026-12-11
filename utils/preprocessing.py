
import pandas as pd

from pathlib import Path


# Dataset paths

project_folder = Path(__file__).resolve().parent.parent

input_path = project_folder / "data" / "students.csv"

output_path = project_folder / "data" / "cleaned_students.csv"


# Load the original dataset

def load_dataset():

    if not input_path.exists():

        raise FileNotFoundError(
            "Original student dataset not found."
        )

    df = pd.read_csv(input_path)

    df.columns = df.columns.str.strip()

    print("Dataset loaded successfully.")

    print("Original dataset shape:", df.shape)

    return df


# Check duplicate records

def check_duplicates(df):

    duplicates = df.duplicated().sum()

    print("\nDuplicate records:", duplicates)

    return df


# Handle missing values

def handle_missing_values(df):

    print("\nMissing values before cleaning:")

    print(df.isnull().sum())

    columns = [
        "Teacher_Quality",
        "Parental_Education_Level",
        "Distance_from_Home"
    ]

    for column in columns:

        if df[column].isnull().any():

            mode = df[column].mode()

            if not mode.empty:

                df[column] = df[column].fillna(
                    mode.iloc[0]
                )

            else:

                df[column] = df[column].fillna(
                    "Unknown"
                )

    print("\nMissing values after cleaning:")

    print(df.isnull().sum())

    return df


# Check and correct examination scores

def correct_exam_scores(df):

    print("\nExam Score Validation")

    above_limit = df["Exam_Score"] > 100

    below_limit = df["Exam_Score"] < 0

    print("Scores above 100:", above_limit.sum())

    print("Scores below 0:", below_limit.sum())

    print(
        "Missing scores:",
        df["Exam_Score"].isnull().sum()
    )

    if below_limit.any():

        raise ValueError(
            "Negative examination scores found."
        )

    if df["Exam_Score"].isnull().any():

        raise ValueError(
            "Missing examination scores found."
        )

    if above_limit.any():

        print("\nScores requiring correction:")

        print(df.loc[above_limit, ["Exam_Score"]])

        df["Exam_Score"] = df["Exam_Score"].clip(
            upper=100
        )

        print(
            "Scores above 100 have been capped at 100."
        )

    else:

        print("No score correction required.")

    return df


# Check other numerical values

def validate_data(df):

    print("\nData Validation")

    invalid_attendance = (
        ~df["Attendance"].between(0, 100)
    ).sum()

    invalid_hours = (
        df["Hours_Studied"] < 0
    ).sum()

    invalid_sleep = (
        ~df["Sleep_Hours"].between(0, 24)
    ).sum()

    invalid_scores = (
        ~df["Exam_Score"].between(0, 100)
    ).sum()

    print("Invalid attendance:", invalid_attendance)

    print("Invalid study hours:", invalid_hours)

    print("Invalid sleep hours:", invalid_sleep)

    print("Invalid exam scores:", invalid_scores)

    if any([
        invalid_attendance,
        invalid_hours,
        invalid_sleep,
        invalid_scores
    ]):

        raise ValueError(
            "Invalid numerical values found in the dataset."
        )

    print("Data validation completed successfully.")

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

    print("\nAdditional features created successfully.")

    return df


# Save the cleaned dataset

def save_dataset(df):

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False
    )

    print("\nCleaned dataset saved successfully.")

    print("File location:", output_path)


# Display preprocessing summary

def show_summary(df):

    print("\n" + "=" * 45)

    print("PREPROCESSING SUMMARY")

    print("=" * 45)

    print("Total records:", len(df))

    print("Total columns:", len(df.columns))

    print("Dataset shape:", df.shape)

    print(
        "Missing values:",
        df.isnull().sum().sum()
    )

    print(
        "Highest exam score:",
        df["Exam_Score"].max()
    )

    print(
        "Lowest exam score:",
        df["Exam_Score"].min()
    )

    print(
        "Average exam score:",
        round(df["Exam_Score"].mean(), 2)
    )

    print("\nPerformance distribution:")

    print(df["Performance_Level"].value_counts())

    print("\nAttendance distribution:")

    print(df["Attendance_Level"].value_counts())

    print("\nExamination results:")

    print(df["Result"].value_counts())

    print("\nPreprocessing completed successfully.")


# Main preprocessing workflow

def main():

    df = load_dataset()

    df = check_duplicates(df)

    df = handle_missing_values(df)

    df = correct_exam_scores(df)

    df = validate_data(df)

    df = create_features(df)

    save_dataset(df)

    show_summary(df)


if __name__ == "__main__":

    main()
