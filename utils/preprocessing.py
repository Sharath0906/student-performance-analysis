
import pandas as pd
from pathlib import Path

data_folder = Path(__file__).resolve().parent.parent / "data"

df = pd.read_csv(data_folder / "students.csv")

print("Original dataset shape:", df.shape)

# Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Fill missing categorical values
columns = [
    "Teacher_Quality",
    "Parental_Education_Level",
    "Distance_from_Home"
]

for col in columns:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate records:", df.duplicated().sum())

# Check numerical values
print("\nNumerical summary:")
print(df.describe())

print("\nInvalid attendance values:")
print(df[~df["Attendance"].between(0, 100)])

print("\nExam scores outside 0-100:")
print(df[~df["Exam_Score"].between(0, 100)])

print("\nNegative study hours:")
print(df[df["Hours_Studied"] < 0])

print("\nInvalid sleep hours:")
print(df[~df["Sleep_Hours"].between(0, 24)])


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


# Create new features
df["Performance_Level"] = df["Exam_Score"].apply(performance_level)

df["Attendance_Level"] = df["Attendance"].apply(attendance_level)

df["Result"] = df["Exam_Score"].apply(
    lambda score: "Pass" if score >= 40 else "Fail"
)

# Save the cleaned dataset
df.to_csv(data_folder / "cleaned_students.csv", index=False)

print("\nCleaned dataset saved successfully")
print("Final dataset shape:", df.shape)

print("\nPerformance distribution:")
print(df["Performance_Level"].value_counts())

print("\nResult distribution:")
print(df["Result"].value_counts())
