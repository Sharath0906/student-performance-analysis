# Student Performance Analytics and Academic Decision Support System

## Live Application

Access the deployed application here:

[Launch AI-AcademIQ](https://ai-academiq.streamlit.app/)

The application is hosted on Streamlit Community Cloud.

A machine learning and data analytics application for understanding student academic performance, predicting examination scores and exploring possible academic improvement scenarios.

## About the Project

I developed this project to understand how different academic, personal and environmental factors are associated with student performance.

Initially, the project focused on data cleaning, exploratory data analysis and visualization. Later, I extended it by adding machine learning, interactive predictions, What-if Analysis, a Target Score Planner and Explainable AI using SHAP.

The application is built using Streamlit, allowing users to interact with the dataset and machine learning model without writing code.

## Project Objectives

- Analyze student academic performance.
- Understand relationships between different academic factors.
- Identify students who may require additional academic support.
- Predict examination scores using machine learning.
- Explore how changes in student inputs affect predicted scores.
- Generate model-based academic improvement plans.
- Explain individual predictions using SHAP.

## Features

| Feature | Description |
|---|---|
| Home Dashboard | Displays important academic performance metrics. |
| Dataset Explorer | Allows users to explore and download student records. |
| Performance Analysis | Visualizes academic performance and study patterns. |
| Factor Analysis | Compares performance across different student characteristics. |
| Correlation Analysis | Identifies linear relationships between numerical variables. |
| Academic Risk Analysis | Identifies students using configurable attendance and score thresholds. |
| Student Prediction | Predicts examination scores using a trained regression model. |
| What-if Analysis | Compares original and modified student predictions. |
| Target Score Planner | Searches for possible input combinations to reach a target score. |
| Prediction Explanation | Explains individual predictions using SHAP. |
| Model Evaluation | Displays model comparison results and evaluation metrics. |
| CSV Upload | Allows users to analyze compatible student datasets. |

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| Pandas | Data cleaning and manipulation |
| NumPy | Numerical calculations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Plotly | Interactive charts |
| Scikit-learn | Machine learning |
| Streamlit | Interactive web application |
| SHAP | Explainable AI |
| Joblib | Model storage and loading |
| Unittest | Automated testing |
| Git and GitHub | Version control |

## Dataset

The project uses the Student Performance Factors dataset available on Kaggle.

Dataset source: https://www.kaggle.com/datasets/lainguyn123/student-performance-factors

| Parameter | Details |
|---|---|
| Total records | 6,607 |
| Original columns | 20 |
| Input features | 19 |
| Target variable | Exam_Score |
| Cleaned dataset columns | 23 |

The dataset contains information related to study hours, attendance, previous scores, motivation, tutoring sessions, family background and learning environment.

## Data Preprocessing

Before performing analysis and training the machine learning models, the dataset is cleaned and validated.

The preprocessing steps include:

- Checking missing values and duplicate records.
- Handling missing categorical values.
- Validating numerical ranges.
- Correcting examination scores above 100.
- Creating additional analytical columns.
- Saving the cleaned dataset.

During data validation, one examination score of 101 was identified. Since the application assumes examinations are scored out of 100, this value was capped at 100.

The original dataset was preserved without modification, and all 6,607 records were retained.

The additional analytical columns are Performance_Level, Attendance_Level and Result.

## Dataset Summary

| Metric | Value |
|---|---:|
| Total Students | 6,607 |
| Average Exam Score | 67.24 |
| Average Attendance | 79.98% |
| Highest Exam Score | 100 |
| Lowest Exam Score | 55 |
| Average Study Hours | 19.98 |
| Pass Rate | 100% |
| At-Risk Students | 67 |

The pass rate and academic risk count are calculated using the thresholds defined in the application.



### Dataset Attribution and License

- Dataset: Student Performance Factors
- Published by: lainguyn123
- Platform: Kaggle
- License: CC0 1.0 Universal (Public Domain)
- Dataset Source: https://www.kaggle.com/datasets/lainguyn123/student-performance-factors
- License Details: https://creativecommons.org/publicdomain/zero/1.0/

The dataset is used for exploratory data analysis,
machine learning and academic performance prediction.

The original dataset is preserved without modification.
The cleaned dataset includes missing-value handling,
exam score correction and additional analytical columns.

Credit is given to the original dataset publisher.


## Machine Learning

I compared five regression algorithms to identify the model that performed best on the dataset.

The data was divided into training and testing sets using an 80:20 split.

- Training records: 5,285
- Testing records: 1,322
- Random state: 42
- Cross-validation folds: 5

Numerical features are processed using median imputation and standardization. Categorical features are processed using mode imputation and one-hot encoding.

Preprocessing and model training are combined into a Scikit-learn pipeline.

## Model Comparison

| Model | Cross-Validation RMSE |
|---|---:|
| Ridge Regression | 2.050163 |
| Linear Regression | 2.050183 |
| Gradient Boosting | 2.198623 |
| Random Forest | 2.397347 |
| Decision Tree | 3.349226 |

Ridge Regression was selected because it achieved the lowest cross-validation RMSE. Its performance was very close to Linear Regression.

## Model Evaluation

The selected Ridge Regression model was evaluated using the held-out testing dataset.

| Evaluation Metric | Value |
|---|---:|
| Mean Absolute Error | 0.4523 |
| Mean Squared Error | 3.2558 |
| Root Mean Squared Error | 1.8044 |
| R² Score | 0.7697 |

The model explains approximately 76.97% of the examination score variance in the testing dataset.

Although the average absolute prediction error is relatively low, some individual predictions have considerably larger errors.

## What-if Analysis

This feature allows users to explore how changes in selected student inputs affect predicted examination scores.

Users can modify:

- Study hours
- Attendance
- Tutoring sessions
- Sleep hours
- Motivation level

The application compares the original prediction with the modified prediction and displays the estimated score difference.

These comparisons represent model-based scenarios rather than guaranteed improvements.

## Target Score Planner

The Target Score Planner helps users explore possible combinations of study hours, attendance and tutoring sessions for a desired examination score.

The application generates candidate scenarios, predicts their scores and ranks suitable plans using a predefined effort score.

If the target cannot be reached within the specified limits, the application displays the highest estimated achievable score and the remaining gap.

The effort score is a simple project-defined heuristic and does not measure actual student effort.

## Explainable AI

SHAP is used to explain individual student predictions.

The application displays:

- Baseline prediction
- Positive and negative feature contributions
- SHAP contribution chart
- Waterfall chart
- Local feature importance
- Mathematical verification
- Downloadable explanation report

The encoded feature contributions are grouped into the 19 original input features for easier interpretation.

### Explanation Verification

An example from the application:

| Parameter | Value |
|---|---:|
| Baseline Score | 67.1705 |
| Total SHAP Contribution | 0.3469 |
| Reconstructed Score | 67.5174 |
| Model Prediction | 67.5174 |
| Displayed Difference | 0 |

This verifies that the SHAP explanation reconstructs the model prediction for the selected student.

## Academic Risk Analysis

The application uses configurable thresholds to identify students who may require additional academic support.

The default conditions are:

- Attendance below 75%.
- Examination score below 60.

A student is flagged when both conditions are satisfied.

Using these conditions, 67 students are identified in the default dataset.

This is a simple rule-based analytical feature, not a validated academic risk assessment system.

## Project Workflow

1. Load the original student dataset.
2. Clean and validate the data.
3. Perform exploratory data analysis.
4. Generate analytical reports.
5. Compare machine learning models.
6. Train and evaluate the selected model.
7. Save the trained model.
8. Integrate the model with Streamlit.
9. Generate student predictions.
10. Explore alternative scenarios and target scores.
11. Explain predictions using SHAP.

## Installation and Setup

Clone or download the repository and open the project folder.

Create a virtual environment:

    python -m venv venv

Activate the virtual environment on Windows:

    venv\Scripts\activate

Install the required packages:

    pip install -r requirements.txt

Prepare the dataset:

    python utils/preprocessing.py

Generate analytical reports:

    python analysis.py

Train the machine learning model:

    python train_model.py

Run the Streamlit application:

    streamlit run app.py

## Testing

The project uses Python's unittest module to test data preprocessing, prediction consistency, scenario generation, target score planning, SHAP reconstruction and model evaluation reports.

Run the automated tests using:

    python -m unittest discover -s tests -v

Manual application testing is also used to check navigation, filters, file uploads, charts and report downloads.

## Limitations

- Predictions depend on the quality and characteristics of the available dataset.
- The model may underestimate unusually high examination scores.
- Correlation does not establish causation.
- What-if Analysis does not guarantee actual academic improvement.
- Target Score Planner recommendations depend on predefined input limits and effort calculations.
- SHAP explains model behavior rather than causal relationships.
- The model includes personal and socioeconomic features, and fairness has not been independently evaluated.
- Uploaded datasets are used for analysis and do not automatically retrain the model.

This application is intended as a demonstration of data analytics and machine learning techniques. It should not be used as the sole basis for consequential academic decisions.

## What I Learned

While developing this project, I gained practical experience in data preprocessing, exploratory data analysis, regression models, cross-validation, interactive dashboard development and model evaluation.

Adding What-if Analysis, target planning and SHAP helped me understand how machine learning models can be integrated into interactive analytical applications and how their predictions can be interpreted.

I also learned the importance of validating data, testing application functionality and documenting model limitations.

## Future Improvements

- Evaluate model performance on additional datasets.
- Improve predictions for unusually high examination scores.
- Perform fairness analysis across student groups.
- Explore more realistic academic planning constraints.
- Add model uncertainty estimates.
- Improve application accessibility and mobile responsiveness.


## System Architecture

```mermaid
flowchart TD

    A[Student Performance Dataset]

    A --> B[Data Preprocessing]
    A --> C[Training Data Preparation]

    B --> D[Cleaned Dataset]
    D --> E[Exploratory Data Analysis]
    E --> F[Analytical Reports]

    C --> G[Feature and Target Separation]
    G --> H[Training and Testing Split]
    H --> I[Machine Learning Pipeline]

    I --> J[Compare Five Regression Models]

    J --> K[Linear Regression]
    J --> L[Ridge Regression]
    J --> M[Decision Tree]
    J --> N[Random Forest]
    J --> O[Gradient Boosting]

    K --> P[Best Model Selection]
    L --> P
    M --> P
    N --> P
    O --> P

    P --> Q[Model Evaluation]
    P --> R[Saved Ridge Regression Model]

    D --> S[Streamlit Application]
    F --> S
    Q --> S
    R --> S

    S --> T[Data Analytics Dashboard]
    S --> U[Student Prediction]
    S --> V[Model Evaluation Dashboard]

    T --> W[Performance Analysis]
    T --> X[Factor and Correlation Analysis]
    T --> Y[Academic Risk Analysis]

    U --> Z[What-if Analysis]
    U --> AA[Target Score Planner]
    U --> AB[Explainable AI using SHAP]

    AB --> AC[Mathematical Verification]
```

## Project Structure

```text
Student_Perfrmance_Analysis/
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│   └── style.css
│
├── data/
│   ├── students.csv
│   └── cleaned_students.csv
│
├── models/
│   └── performance_model.pkl
│
├── reports/
│   ├── correlation.csv
│   ├── at_risk_students.csv
│   ├── model_comparison.csv
│   ├── model_evaluation.csv
│   ├── predictions.csv
│   ├── actual_vs_predicted.png
│   └── test_results.txt
│
├── utils/
│   ├── preprocessing.py
│   ├── data_loader.py
│   ├── dashboard.py
│   ├── visualization.py
│   ├── filters.py
│   ├── prediction.py
│   ├── what_if.py
│   ├── target_planner.py
│   ├── explainability.py
│   ├── logger.py
│   └── ui.py
│
├── tests/
│   ├── test_project.py
│   └── test_advanced.py
│
├── screenshots/
│
├── app.py
├── analysis.py
├── train_model.py
├── requirements.txt
├── .gitignore
└── README.md
```
