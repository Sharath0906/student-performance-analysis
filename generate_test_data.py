
import pandas as pd
from pathlib import Path


project_folder = Path(__file__).resolve().parent

test_folder = project_folder / "test_data"

test_folder.mkdir(exist_ok=True)

df = pd.read_csv(
    project_folder / "data" / "students.csv"
)


# Test 1: Valid dataset
df.head(100).to_csv(
    test_folder / "valid_dataset.csv",
    index=False
)


# Test 2: Missing required column
missing_column = df.head(100).drop(
    columns=["Exam_Score"]
)

missing_column.to_csv(
    test_folder / "missing_column.csv",
    index=False
)


# Test 3: Empty dataset
df.head(0).to_csv(
    test_folder / "empty_dataset.csv",
    index=False
)


# Test 4: Invalid numerical values
invalid_data = df.head(100).copy()

invalid_data["Attendance"] = "Invalid"

invalid_data.to_csv(
    test_folder / "invalid_numeric.csv",
    index=False
)


# Test 5: Missing categorical values
missing_values = df.head(100).copy()

missing_values.loc[
    missing_values.index[:5],
    "Teacher_Quality"
] = None

missing_values.to_csv(
    test_folder / "missing_values.csv",
    index=False
)


print("All test datasets generated successfully.")
