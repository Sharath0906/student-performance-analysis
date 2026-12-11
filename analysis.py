import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

file_path = Path(__file__).parent / "data" / "cleaned_students.csv"

df = pd.read_csv(file_path)

print("Dataset shape:", df.shape)
print(df.head())

print("\nStatistical Summary")
print(df.describe().round(2))

print("\nAverage Exam Score:", round(df["Exam_Score"].mean(), 2))
print("Median Exam Score:", df["Exam_Score"].median())
print("Highest Score:", df["Exam_Score"].max())
print("Lowest Score:", df["Exam_Score"].min())
print("Standard Deviation:", round(df["Exam_Score"].std(), 2))

plt.figure(figsize=(8, 5))

sns.histplot(df["Exam_Score"], bins=25, kde=True)

plt.title("Distribution of Exam Scores")
plt.xlabel("Exam Score")
plt.ylabel("Number of Students")

plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))

sns.regplot(
    data=df,
    x="Hours_Studied",
    y="Exam_Score",
    scatter_kws={"alpha": 0.3},
    line_kws={"color": "red"}
)

plt.title("Study Hours vs Exam Score")
plt.xlabel("Study Hours per Week")
plt.ylabel("Exam Score")

plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))

sns.regplot(
    data=df,
    x="Attendance",
    y="Exam_Score",
    scatter_kws={"alpha": 0.3},
    line_kws={"color": "red"}
)

plt.title("Attendance vs Exam Score")
plt.xlabel("Attendance Percentage")
plt.ylabel("Exam Score")

plt.tight_layout()
plt.show()

attendance_scores = df.groupby("Attendance_Level")["Exam_Score"].mean()

print("\nAttendance-wise Average Scores:")
print(attendance_scores.round(2))

sleep_scores = df.groupby("Sleep_Hours")["Exam_Score"].mean()

print("\nSleep Hours Analysis:")
print(sleep_scores.round(2))

plt.figure(figsize=(8, 5))

plt.plot(sleep_scores.index, sleep_scores.values, marker="o")

plt.title("Sleep Hours vs Average Exam Score")
plt.xlabel("Sleep Hours")
plt.ylabel("Average Exam Score")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Motivation_Level",
    y="Exam_Score",
    order=["Low", "Medium", "High"]
)

plt.title("Motivation Level vs Exam Score")
plt.xlabel("Motivation Level")
plt.ylabel("Exam Score")

plt.tight_layout()
plt.show()

columns = [
    "Family_Income",
    "Internet_Access",
    "Teacher_Quality",
    "School_Type",
    "Parental_Involvement",
    "Access_to_Resources",
    "Extracurricular_Activities",
    "Peer_Influence",
    "Gender"
]

for col in columns:
    print("\nAnalysis of", col)

    average_scores = df.groupby(col)["Exam_Score"].mean()

    print(average_scores.round(2))

numeric_data = df.select_dtypes(include="number")

correlation = numeric_data.corr()

print("\nCorrelation with Exam Score:")

print(correlation["Exam_Score"].sort_values(ascending=False))

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1
)

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.show()

at_risk = df[
    (df["Attendance"] < 75) &
    (df["Exam_Score"] < 60)
]

print("\nStudents Requiring Academic Support:", len(at_risk))

print(at_risk[
    ["Hours_Studied", "Attendance", "Previous_Scores", "Exam_Score"]
].head(10))

risk_percentage = len(at_risk) / len(df) * 100

print("At-risk Percentage:", round(risk_percentage, 2))


reports_folder = Path(__file__).parent / "reports"

reports_folder.mkdir(exist_ok=True)

correlation.to_csv(reports_folder / "correlation.csv")

at_risk.to_csv(
    reports_folder / "at_risk_students.csv",
    index=False
)

print("\nAnalysis reports saved successfully.")