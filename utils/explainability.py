
import streamlit as st
import pandas as pd
import numpy as np
import shap
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from sklearn.model_selection import train_test_split

from utils.prediction import load_model, model_path
from utils.what_if import predict_score
from utils.logger import logger


project_folder = Path(__file__).resolve().parent.parent

dataset_path = project_folder / "data" / "students.csv"


@st.cache_data
def load_background(file_path, modified_time, features):

    df = pd.read_csv(file_path)

    df = df.dropna(subset=["Exam_Score"])

    X = df[list(features)]

    X_train, _ = train_test_split(
        X,
        test_size=0.2,
        random_state=42
    )

    return X_train.sample(
        n=min(100, len(X_train)),
        random_state=42
    )


def transform_data(preprocessor, data):

    transformed = preprocessor.transform(data)

    if hasattr(transformed, "toarray"):

        transformed = transformed.toarray()

    return transformed


@st.cache_resource
def load_explainer(
    model_file,
    model_modified,
    data_file,
    data_modified
):

    model = load_model(
        model_file,
        model_modified
    )

    preprocessor = model.steps[0][1]

    regressor = model.steps[-1][1]

    if not hasattr(regressor, "coef_"):

        raise ValueError(
            "The selected model is not compatible "
            "with SHAP Linear Explainer."
        )

    features = tuple(model.feature_names_in_)

    background = load_background(
        data_file,
        data_modified,
        features
    )

    transformed_background = transform_data(
        preprocessor,
        background
    )

    masker = shap.maskers.Independent(
        transformed_background
    )

    explainer = shap.LinearExplainer(
        regressor,
        masker
    )

    return explainer


def group_features(
    original_features,
    transformed_features,
    shap_values,
    student
):

    contributions = {
        feature: 0.0
        for feature in original_features
    }

    sorted_features = sorted(
        original_features,
        key=len,
        reverse=True
    )

    for name, value in zip(
        transformed_features,
        shap_values
    ):

        clean_name = name.split("__", 1)[-1]

        matched_feature = None

        for feature in sorted_features:

            if (
                clean_name == feature
                or clean_name.startswith(feature + "_")
            ):

                matched_feature = feature

                break

        if matched_feature is None:

            raise ValueError(
                f"Unknown transformed feature: {name}"
            )

        contributions[matched_feature] += float(value)

    rows = []

    for feature, contribution in contributions.items():

        rows.append({
            "Feature": feature.replace("_", " "),
            "Student Value": str(student[feature]),
            "SHAP Value": contribution,
            "Importance": abs(contribution)
        })

    result = pd.DataFrame(rows)

    return result.sort_values(
        "Importance",
        ascending=False
    ).reset_index(drop=True)


def calculate_shap(model, explainer, input_df):

    features = list(model.feature_names_in_)

    input_df = input_df[features]

    if len(input_df) != 1:

        raise ValueError(
            "Select exactly one student for explanation."
        )

    preprocessor = model.steps[0][1]

    transformed_input = transform_data(
        preprocessor,
        input_df
    )

    explanation = explainer(transformed_input)

    shap_values = np.asarray(
        explanation.values
    ).reshape(-1)

    baseline = float(
        np.asarray(
            explanation.base_values
        ).reshape(-1)[0]
    )

    transformed_features = (
        preprocessor.get_feature_names_out()
    )

    if len(shap_values) != len(transformed_features):

        raise ValueError(
            "SHAP values and transformed features "
            "do not match."
        )

    if (
        not np.isfinite(shap_values).all()
        or not np.isfinite(baseline)
    ):

        raise ValueError("Invalid SHAP values.")

    contributions = group_features(
        features,
        transformed_features,
        shap_values,
        input_df.iloc[0]
    )

    return baseline, contributions


def show_summary(baseline, predicted):

    st.subheader("Prediction Summary")

    difference = predicted - baseline

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Baseline Score",
        f"{baseline:.2f}"
    )

    col2.metric(
        "Predicted Score",
        f"{predicted:.2f}"
    )

    col3.metric(
        "Net Contribution",
        f"{difference:+.2f}"
    )

    st.caption(
        "The baseline is the average model prediction "
        "for the selected background records."
    )


def show_contribution_chart(contributions):

    st.subheader("Feature Contributions")

    chart_data = contributions.head(12).copy()

    chart_data = chart_data.sort_values(
        "SHAP Value"
    )

    chart_data["Contribution"] = np.where(
        chart_data["SHAP Value"] >= 0,
        "Positive",
        "Negative"
    )

    fig = px.bar(
        chart_data,
        x="SHAP Value",
        y="Feature",
        color="Contribution",
        orientation="h",
        text_auto=".2f",
        hover_data=["Student Value"],
        color_discrete_map={
            "Positive": "#16A34A",
            "Negative": "#DC2626"
        }
    )

    fig.add_vline(
        x=0,
        line_color="gray"
    )

    fig.update_layout(
        xaxis_title="Contribution to Predicted Score",
        yaxis_title="",
        legend_title="",
        height=500
    )

    fig.update_layout(
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    ),
    margin=dict(
        l=20,
        r=30,
        t=60,
        b=40
    )
)


    st.plotly_chart(fig)

    st.caption(
        "Positive contributions increase the prediction "
        "relative to the baseline. Negative contributions "
        "decrease it."
    )


def show_waterfall(baseline, predicted, contributions):

    st.subheader("Prediction Breakdown")

    top_features = contributions.head(8)

    other_contribution = contributions.iloc[8:][
        "SHAP Value"
    ].sum()

    labels = ["Baseline"]

    values = [baseline]

    measures = ["absolute"]

    for _, row in top_features.iterrows():

        labels.append(row["Feature"])

        values.append(row["SHAP Value"])

        measures.append("relative")

    if len(contributions) > 8:

        labels.append("Other Factors")

        values.append(other_contribution)

        measures.append("relative")

    labels.append("Predicted Score")

    values.append(0)

    measures.append("total")

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            text=[
                f"{baseline:.2f}",
                *[
                    f"{value:+.2f}"
                    for value in values[1:-1]
                ],
                f"{predicted:.2f}"
            ],
            textposition="outside",
            increasing={
                "marker": {
                    "color": "#16A34A"
                }
            },
            decreasing={
                "marker": {
                    "color": "#DC2626"
                }
            },
            totals={
                "marker": {
                    "color": "#2563EB"
                }
            },
            connector={
                "line": {
                    "color": "#94A3B8"
                }
            }
        )
    )

    fig.update_layout(
        height=500,
        showlegend=False,
        yaxis_title="Predicted Exam Score",
        xaxis_tickangle=-35
    )

    st.plotly_chart(fig)

    st.caption(
        "The waterfall chart shows how the baseline "
        "and feature contributions combine to produce "
        "the predicted score."
    )


def show_importance(contributions):

    st.subheader("Individual Feature Importance")

    chart_data = contributions.head(10)

    fig = px.bar(
        chart_data,
        x="Importance",
        y="Feature",
        orientation="h",
        text_auto=".2f",
        color_discrete_sequence=["#2563EB"]
    )

    fig.update_layout(
        yaxis={
            "categoryorder": "total ascending"
        },
        xaxis_title="Absolute SHAP Value",
        yaxis_title="",
        height=420
    )

    st.plotly_chart(fig)

    st.caption(
        "Higher absolute SHAP values indicate stronger "
        "contributions to this individual prediction."
    )


def show_insights(contributions):

    st.subheader("Prediction Insights")

    positive = contributions[
        contributions["SHAP Value"] > 0.005
    ].head(3)

    negative = contributions[
        contributions["SHAP Value"] < -0.005
    ].head(3)

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Positive Contributions**")

        if positive.empty:

            st.info(
                "No notable positive contributions."
            )

        for _, row in positive.iterrows():

            st.success(
                f'{row["Feature"]}: '
                f'{row["SHAP Value"]:+.2f} marks'
            )

    with col2:

        st.markdown("**Negative Contributions**")

        if negative.empty:

            st.info(
                "No notable negative contributions."
            )

        for _, row in negative.iterrows():

            st.warning(
                f'{row["Feature"]}: '
                f'{row["SHAP Value"]:+.2f} marks'
            )

    st.caption(
        "These contributions explain model behavior, "
        "not the causal effects of student characteristics."
    )


def show_verification(
    baseline,
    predicted,
    contributions
):

    st.subheader("Explanation Verification")

    total_contribution = contributions[
        "SHAP Value"
    ].sum()

    reconstructed_score = (
        baseline + total_contribution
    )

    difference = abs(
        reconstructed_score - predicted
    )

    verification = pd.DataFrame({
        "Description": [
            "Baseline Score",
            "Total SHAP Contribution",
            "Reconstructed Score",
            "Model Prediction",
            "Difference"
        ],
        "Value": [
            baseline,
            total_contribution,
            reconstructed_score,
            predicted,
            difference
        ]
    })

    st.dataframe(
        verification.round(6),
        hide_index=True
    )

    if np.isclose(
        reconstructed_score,
        predicted,
        atol=0.0001,
        rtol=0
    ):

        st.success(
            "SHAP contributions match the model prediction."
        )

    else:

        st.error(
            "SHAP contributions do not match "
            "the model prediction."
        )


def explanation_page():

    st.title("Student Prediction Explanation")

    st.write(
        "Understand how individual student factors "
        "contribute to the predicted examination score."
    )

    st.caption(
        "Explainable AI using SHAP"
    )

    if not model_path.exists():

        st.error("Trained model not found.")

        st.code("python train_model.py")

        return

    if not dataset_path.exists():

        st.error("Background dataset not found.")

        return

    if "prediction_input" not in st.session_state:

        st.info(
            "Generate a student prediction first "
            "from the Prediction page."
        )

        return

    try:

        model = load_model(
            str(model_path),
            model_path.stat().st_mtime_ns
        )

        input_df = st.session_state[
            "prediction_input"
        ].copy()

        predicted = predict_score(
            model,
            input_df
        )

        with st.spinner(
            "Calculating feature contributions..."
        ):

            explainer = load_explainer(
                str(model_path),
                model_path.stat().st_mtime_ns,
                str(dataset_path),
                dataset_path.stat().st_mtime_ns
            )

            baseline, contributions = calculate_shap(
                model,
                explainer,
                input_df
            )

        reconstructed_score = (
            baseline
            + contributions["SHAP Value"].sum()
        )

        if not np.isclose(
            reconstructed_score,
            predicted,
            atol=0.0001,
            rtol=0
        ):

            show_verification(
                baseline,
                predicted,
                contributions
            )

            return

        show_summary(
            baseline,
            predicted
        )

        st.divider()

        show_contribution_chart(contributions)

        st.divider()

        show_waterfall(
            baseline,
            predicted,
            contributions
        )

        st.divider()

        show_importance(contributions)

        st.divider()

        show_insights(contributions)

        st.divider()

        st.subheader("Detailed Feature Contributions")

        st.dataframe(
            contributions.round(4),
            hide_index=True
        )

        st.caption(
            f"Original features explained: "
            f"{len(contributions)}"
        )

        show_verification(
            baseline,
            predicted,
            contributions
        )

        report = contributions.copy()

        report["Baseline_Score"] = baseline

        report["Predicted_Score"] = predicted

        st.download_button(
            "Download Explanation Report",
            data=report.to_csv(index=False),
            file_name="prediction_explanation.csv",
            mime="text/csv"
        )

        st.caption(
            "SHAP explains the trained model's predictions. "
            "The results depend on the background sample "
            "and should not be used for consequential "
            "academic decisions."
        )

    except Exception:

        logger.exception("SHAP explanation failed.")

        st.error(
            "Unable to explain the prediction. "
            "Please check the application logs."
        )
