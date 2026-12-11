
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    cross_val_score
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# Project folders

project_folder = Path(__file__).resolve().parent

dataset_path = project_folder / "data" / "students.csv"

models_folder = project_folder / "models"

reports_folder = project_folder / "reports"

models_folder.mkdir(parents=True, exist_ok=True)

reports_folder.mkdir(parents=True, exist_ok=True)


# Load and prepare the dataset

def load_dataset():

    if not dataset_path.exists():

        raise FileNotFoundError(
            "Student dataset not found."
        )

    df = pd.read_csv(dataset_path)

    df.columns = df.columns.str.strip()

    print("Dataset loaded successfully.")

    print("Original dataset shape:", df.shape)

    df["Exam_Score"] = pd.to_numeric(
        df["Exam_Score"],
        errors="coerce"
    )

    df["Exam_Score"] = df["Exam_Score"].replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=["Exam_Score"]
    ).copy()

    if df.empty:

        raise ValueError(
            "No valid examination scores found."
        )

    if (df["Exam_Score"] < 0).any():

        raise ValueError(
            "Negative examination scores found."
        )

    # Correct examination scores above 100

    invalid_scores = (df["Exam_Score"] > 100).sum()

    print("\nExam Score Validation")

    print("Scores above 100:", invalid_scores)

    df["Exam_Score"] = df["Exam_Score"].clip(
        upper=100
    )

    print(
        "Highest examination score:",
        df["Exam_Score"].max()
    )

    print("Total records:", len(df))

    return df


# Separate input features and target

def prepare_features(df):

    X = df.drop(columns=["Exam_Score"])

    y = df["Exam_Score"]

    print("\nInput features:", X.shape[1])

    print("Target variable: Exam_Score")

    return X, y


# Create preprocessing pipeline

def create_preprocessor(X):

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    print("\nNumerical features:", len(numeric_features))

    print("Categorical features:", len(categorical_features))

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_features
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        ]
    )

    return preprocessor


# Define machine learning models

def get_models():

    models = {

        "Linear Regression": LinearRegression(),

        "Ridge Regression": Ridge(
            alpha=1.0
        ),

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

    return models


# Compare models using cross-validation

def compare_models(X_train, y_train):

    models = get_models()

    results = []

    best_model = None

    best_model_name = None

    best_rmse = float("inf")

    print("\n" + "=" * 50)

    print("MODEL COMPARISON")

    print("=" * 50)

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        preprocessor = create_preprocessor(X_train)

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model)
            ]
        )

        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=5,
            scoring="neg_root_mean_squared_error",
            error_score="raise"
        )

        cv_rmse = -scores.mean()

        results.append({
            "Model": model_name,
            "CV_RMSE": cv_rmse
        })

        print(f"Cross-validation RMSE: {cv_rmse:.4f}")

        if cv_rmse < best_rmse:

            best_rmse = cv_rmse

            best_model_name = model_name

            best_model = pipeline

    comparison_df = pd.DataFrame(results)

    comparison_df = comparison_df.sort_values(
        by="CV_RMSE"
    ).reset_index(drop=True)

    comparison_path = (
        reports_folder / "model_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    print("\nModel Comparison Results:")

    print(comparison_df.to_string(index=False))

    print("\nSelected model:", best_model_name)

    print(f"Best CV RMSE: {best_rmse:.4f}")

    return best_model, best_model_name


# Train the selected model

def train_best_model(model, X_train, y_train):

    print("\nTraining the selected model...")

    model.fit(X_train, y_train)

    print("Model training completed successfully.")

    return model


# Evaluate the selected model

def evaluate_model(model, model_name, X_test, y_test):

    predictions = model.predict(X_test)

    if not np.isfinite(predictions).all():

        raise ValueError(
            "The model returned invalid predictions."
        )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_test,
        predictions
    )

    print("\n" + "=" * 50)

    print("MODEL EVALUATION")

    print("=" * 50)

    print("Selected Model:", model_name)

    print(f"MAE  : {mae:.4f}")

    print(f"MSE  : {mse:.4f}")

    print(f"RMSE : {rmse:.4f}")

    print(f"R2   : {r2:.4f}")

    evaluation_df = pd.DataFrame([
        {
            "Model": model_name,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2": r2
        }
    ])

    evaluation_df.to_csv(
        reports_folder / "model_evaluation.csv",
        index=False
    )

    print("\nEvaluation report saved successfully.")

    return predictions


# Save actual and predicted scores

def save_predictions(y_test, predictions):

    predictions_df = pd.DataFrame({

        "Actual_Score": y_test.to_numpy(),

        "Predicted_Score": predictions

    })

    predictions_df.to_csv(
        reports_folder / "predictions.csv",
        index=False
    )

    print("Prediction report saved successfully.")

    return predictions_df


# Generate actual vs predicted score chart

def create_prediction_chart(predictions_df):

    actual = predictions_df["Actual_Score"]

    predicted = predictions_df["Predicted_Score"]

    plt.figure(figsize=(8, 6))

    plt.scatter(
        actual,
        predicted,
        alpha=0.6,
        color="royalblue",
        edgecolors="none",
        label="Student predictions"
    )

    minimum = min(
        actual.min(),
        predicted.min()
    )

    maximum = max(
        actual.max(),
        predicted.max()
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        color="red",
        linestyle="--",
        label="Perfect prediction"
    )

    plt.xlabel("Actual Exam Score")

    plt.ylabel("Predicted Exam Score")

    plt.title("Actual vs Predicted Exam Scores")

    plt.legend()

    plt.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        reports_folder / "actual_vs_predicted.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Prediction chart saved successfully.")


# Save trained machine learning model

def save_model(model):

    model_path = (
        models_folder / "performance_model.pkl"
    )

    joblib.dump(
        model,
        model_path
    )

    print("\nModel saved successfully.")

    print("Model location:", model_path)


# Check compatibility with SHAP Linear Explainer

def check_shap_compatibility(model):

    regressor = model.steps[-1][1]

    print("\nSHAP Compatibility")

    if hasattr(regressor, "coef_"):

        print(
            "Selected model supports SHAP Linear Explainer."
        )

    else:

        print(
            "Selected model requires a different SHAP explainer."
        )

        print(
            "Update explainability.py before using SHAP."
        )


# Main training workflow

def main():

    print("=" * 50)

    print("STUDENT PERFORMANCE MODEL TRAINING")

    print("=" * 50)

    df = load_dataset()

    X, y = prepare_features(df)

    # Split the dataset into training and testing sets

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print("\nTraining records:", len(X_train))

    print("Testing records:", len(X_test))

    # Compare machine learning models

    best_model, best_model_name = compare_models(
        X_train,
        y_train
    )

    # Train the selected model

    best_model = train_best_model(
        best_model,
        X_train,
        y_train
    )

    # Evaluate the selected model

    predictions = evaluate_model(
        best_model,
        best_model_name,
        X_test,
        y_test
    )

    # Save predictions and generate chart

    predictions_df = save_predictions(
        y_test,
        predictions
    )

    create_prediction_chart(predictions_df)

    # Save trained model

    save_model(best_model)

    # Check compatibility with Explainable AI

    check_shap_compatibility(best_model)

    print("\n" + "=" * 50)

    print("TRAINING COMPLETED SUCCESSFULLY")

    print("=" * 50)

    print("Selected model:", best_model_name)

    print("Total input features:", X.shape[1])

    print("Training records:", len(X_train))

    print("Testing records:", len(X_test))

    print("All model reports have been generated.")


if __name__ == "__main__":

    main()
