
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.base import clone
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score


# Load dataset
project_folder = Path(__file__).resolve().parent

df = pd.read_csv(project_folder / "data" / "students.csv")

df = df.dropna(subset=["Exam_Score"])

print("Dataset shape:", df.shape)


# Separate features and target
X = df.drop(columns=["Exam_Score"])
y = df["Exam_Score"]


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# Identify column types
numeric_columns = X_train.select_dtypes(
    include="number"
).columns.tolist()

categorical_columns = X_train.select_dtypes(
    exclude="number"
).columns.tolist()


# Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])


# Regression models
models = {
    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(alpha=1.0),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=8,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        random_state=42
    )
}


# Compare models
results = []

best_model = None
best_model_name = None
best_rmse = float("inf")

for name, model in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", model)
    ])

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring="neg_root_mean_squared_error"
    )

    cv_rmse = -scores.mean()

    results.append({
        "Model": name,
        "CV_RMSE": cv_rmse
    })

    print("CV RMSE:", round(cv_rmse, 4))

    if cv_rmse < best_rmse:

        best_rmse = cv_rmse
        best_model_name = name
        best_model = pipeline


# Train selected model
best_model.fit(X_train, y_train)

y_pred = best_model.predict(X_test)


# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nBest Model:", best_model_name)

print("\nModel Evaluation")

print("MAE:", round(mae, 4))
print("MSE:", round(mse, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))


# Create output folders
models_folder = project_folder / "models"
reports_folder = project_folder / "reports"

models_folder.mkdir(exist_ok=True)
reports_folder.mkdir(exist_ok=True)


# Save trained model
joblib.dump(
    best_model,
    models_folder / "performance_model.pkl"
)


# Save model comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values("CV_RMSE")

print("\nModel Comparison:")
print(results_df.to_string(index=False))

results_df.to_csv(
    reports_folder / "model_comparison.csv",
    index=False
)


# Save evaluation report
evaluation = pd.DataFrame([{
    "Model": best_model_name,
    "MAE": mae,
    "MSE": mse,
    "RMSE": rmse,
    "R2": r2
}])

evaluation.to_csv(
    reports_folder / "model_evaluation.csv",
    index=False
)


# Save actual and predicted scores
predictions = pd.DataFrame({
    "Actual_Score": y_test.to_numpy(),
    "Predicted_Score": y_pred
})

predictions.to_csv(
    reports_folder / "predictions.csv",
    index=False
)

print("\nModel and reports saved successfully.")


# Actual vs predicted graph
plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.5)

minimum = min(y_test.min(), y_pred.min())
maximum = max(y_test.max(), y_pred.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    color="red",
    linestyle="--"
)

plt.xlabel("Actual Exam Score")
plt.ylabel("Predicted Exam Score")
plt.title("Actual vs Predicted Scores")

plt.tight_layout()

plt.savefig(
    reports_folder / "actual_vs_predicted.png",
    dpi=150
)

plt.show()
