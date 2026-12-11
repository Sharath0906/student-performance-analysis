
import streamlit as st
import math


# Reset all dashboard filters
def reset_filters():

    for key in list(st.session_state):

        if key.startswith("filter_"):

            del st.session_state[key]


# Reusable categorical filter
def category_filter(df, column, label, key):

    options = sorted(df[column].dropna().unique())

    selected = st.sidebar.multiselect(
        label,
        options=options,
        default=options,
        key=key
    )

    return selected


# Apply dashboard filters
def apply_filters(df):

    st.sidebar.header("Filters")

    st.sidebar.button(
        "Reset Filters",
        on_click=reset_filters,
        use_container_width=True
    )

    # Gender filter
    gender = category_filter(
        df,
        "Gender",
        "Gender",
        "filter_gender"
    )

    # School type filter
    school = category_filter(
        df,
        "School_Type",
        "School Type",
        "filter_school"
    )

    # Attendance filter
    attendance = st.sidebar.slider(
        "Attendance Range (%)",
        min_value=0,
        max_value=100,
        value=(0, 100),
        key="filter_attendance"
    )

    # Study hours filter
    max_hours = max(
        1, math.ceil(float(df["Hours_Studied"].max()))
    )

    study_hours = st.sidebar.slider(
        "Study Hours per Week",
        min_value=0,
        max_value=max_hours,
        value=(0, max_hours),
        key="filter_hours"
    )

    # Motivation filter
    motivation = category_filter(
        df,
        "Motivation_Level",
        "Motivation Level",
        "filter_motivation"
    )

    # Performance filter
    performance = category_filter(
        df,
        "Performance_Level",
        "Performance Level",
        "filter_performance"
    )

    # Apply all selected filters
    filtered_df = df[
        (df["Gender"].isin(gender)) &
        (df["School_Type"].isin(school)) &
        (df["Attendance"].between(*attendance)) &
        (df["Hours_Studied"].between(*study_hours)) &
        (df["Motivation_Level"].isin(motivation)) &
        (df["Performance_Level"].isin(performance))
    ]

    return filtered_df
