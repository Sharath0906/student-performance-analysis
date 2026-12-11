
# Student Performance Analysis and Prediction

## About the Project

I developed this project to understand how different factors,
such as study hours, attendance, previous scores and learning
conditions, are related to student academic performance.

The project combines data analysis and machine learning with
an interactive Streamlit dashboard. Users can explore student
data, compare different performance factors and estimate
examination scores by entering student details.

## Features

- Interactive dashboard with academic performance statistics
- Dataset exploration and filtering
- Study hours and attendance analysis
- Comparison of different performance factors
- Correlation analysis
- Identification of students who may need academic support
- Student exam score prediction using machine learning
- Model comparison and evaluation
- Custom CSV dataset upload
- Downloadable analysis and prediction reports

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| Pandas | Data cleaning and analysis |
| NumPy | Numerical operations |
| Matplotlib and Seaborn | Exploratory data analysis |
| Plotly | Interactive visualizations |
| Scikit-learn | Machine learning |
| Streamlit | Web application |
| Joblib | Saving and loading the trained model |
| HTML and CSS | Dashboard styling |
| unittest | Application testing |

## Dataset

I used the Student Performance Factors dataset from Kaggle.

The dataset includes information about study hours, attendance,
previous examination scores, sleep hours, motivation, family
background and other learning-related factors.

It contains 19 input features and one target variable,
Exam_Score.

Dataset link:

https://www.kaggle.com/datasets/lainguyn123/student-performance-factors

## Project Workflow

1. Collect and understand the dataset.
2. Clean the data and handle missing values.
3. Perform exploratory data analysis.
4. Visualize important patterns and relationships.
5. Prepare the features for machine learning.
6. Train and compare regression models.
7. Evaluate the selected model.
8. Integrate the model with a Streamlit dashboard.
9. Test the application.

## Machine Learning

Since the target variable is a numerical examination score,
I approached this problem as a regression task.

I trained and compared the following models:

- Linear Regression
- Ridge Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

Before training, missing values were handled using imputation.
Numerical features were standardized, and categorical features
were converted using one-hot encoding.

I used an 80:20 train-test split and five-fold cross-validation
to compare the models.

The model with the lowest cross-validation RMSE was selected
and evaluated on the test dataset.

The selected model was saved using Joblib and integrated into
the Streamlit application.

## Model Evaluation

The models were evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-Squared Score

The evaluation results and model comparison are available
in the reports folder.

The application also includes actual vs predicted score
visualization and prediction error analysis.


### Model Comparison

| Model | Cross-validation RMSE |
|---|---:|
| Ridge Regression | 2.0525 |
| Linear Regression | 2.0525 |
| Gradient Boosting | 2.1928 |
| Random Forest | 2.3990 |
| Decision Tree | 3.3544 |

Ridge Regression was selected as the final model.
Linear Regression achieved nearly identical performance.

Most predictions were close to the actual examination
scores, although the model underestimated some higher
scores.

This shows that the model performs well for many records
but still has room for improvement.


## Application Pages

| Page | Description |
|---|---|
| Home | Overall student performance statistics |
| Dataset | Dataset preview and statistical summary |
| Performance Analysis | Study habits and academic performance |
| Factor Analysis | Comparison of performance-related factors |
| Correlation Analysis | Relationships between numerical features |
| Academic Risk | Identification of records based on selected thresholds |
| Prediction | Exam score prediction and model evaluation |
| About | Information about the project |

## Project Structure

    Student_Perfrmance_Analysis/
    |
    |-- .streamlit/
    |-- assets/
    |-- data/
    |-- models/
    |-- reports/
    |-- utils/
    |   |-- preprocessing.py
    |   |-- data_loader.py
    |   |-- visualization.py
    |   |-- dashboard.py
    |   |-- prediction.py
    |   |-- filters.py
    |   |-- logger.py
    |   |-- ui.py
    |
    |-- tests/
    |   |-- test_project.py
    |
    |-- app.py
    |-- analysis.py
    |-- train_model.py
    |-- generate_test_data.py
    |-- requirements.txt
    |-- README.md
    |-- .gitignore

## How to Run the Project

### 1. Create a virtual environment

    python -m venv venv

### 2. Activate the environment

For Windows:

    venv\Scripts\activate

For Linux or macOS:

    source venv/bin/activate

### 3. Install the required libraries

    pip install -r requirements.txt

### 4. Prepare the dataset

Download the dataset from Kaggle and place it inside
the data folder as students.csv.

Run the preprocessing script:

    python utils/preprocessing.py

### 5. Perform data analysis

    python analysis.py

### 6. Train the machine learning model

    python train_model.py

### 7. Start the application

    streamlit run app.py

The application will open in the browser at:

http://localhost:8501

## Testing

I used Python's unittest framework to test data preprocessing,
dataset quality, model predictions and evaluation reports.

All 15 automated tests passed during local development.

To run the tests:

    python -m unittest discover -s tests -v

## Academic Risk Analysis

The application allows users to identify student records
based on attendance and examination score thresholds.

By default, a record is flagged when both conditions are met:

- Attendance is below 75%.
- Examination score is below 60.

Users can adjust these thresholds through the dashboard.
These are project-defined rules rather than validated
academic assessment criteria.

## What I Learned

While working on this project, I gained practical experience in:

- Cleaning and preparing datasets
- Exploring data using statistical methods
- Creating interactive visualizations
- Training and comparing regression models
- Evaluating machine learning performance
- Integrating a trained model into a web application
- Organizing Python code into reusable modules
- Debugging and testing an application

This project helped me understand how different stages of
a data science project can be connected to build a complete
working application.

## Limitations

- Predictions are based on patterns in the training dataset.
- Predicted scores may differ from actual examination results.
- Academic suggestions are based on predefined rules.
- Uploaded datasets do not automatically retrain the model.
- Model fairness and real-world reliability need further testing.

This project is intended for learning and demonstration,
not for making actual academic decisions.

## Future Improvements

- Add feature importance and model explainability.
- Improve model performance through hyperparameter tuning.
- Support predictions for multiple students.
- Add database integration.
- Generate downloadable PDF reports.
- Deploy the application online.
git 

## System Architecture

The application is divided into two main parts: data analysis
and machine learning. Both are integrated into a Streamlit
dashboard for visualization, analysis and prediction.

```mermaid
flowchart TD
    A[Student Dataset] --> B[Data Cleaning]
    A --> C[Feature Preprocessing]

    B --> D[Cleaned Dataset]
    D --> E[Exploratory Data Analysis]
    E --> F[Charts and Statistical Analysis]

    C --> G[Model Training]
    G --> H[Cross Validation]
    H --> I[Best Model Selection]
    I --> J[Model Evaluation]
    I --> K[Saved Ridge Regression Model]

    F --> L[Streamlit Application]
    J --> L
    K --> L

    L --> M[Interactive Dashboard]
    L --> N[Student Score Prediction]
    L --> O[Academic Risk Analysis]

    N --> P[Academic Suggestions]
    M --> Q[Downloadable Reports]
    N --> Q
    O --> Q
```
