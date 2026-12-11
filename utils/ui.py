
import streamlit as st

from pathlib import Path


project_folder = Path(__file__).resolve().parent.parent


def load_css():

    css_path = project_folder / "assets" / "style.css"

    if css_path.exists():

        css = css_path.read_text(encoding="utf-8")

        st.markdown(
            f"<style>{css}</style>",
            unsafe_allow_html=True
        )

    else:

        st.warning("Custom stylesheet not found.")


def sidebar_brand():

    st.sidebar.markdown("""
<div class="brand-title">Student Analytics</div>
<div class="brand-subtitle">Academic Decision Support</div>
""", unsafe_allow_html=True)


def change_page(page):

    st.session_state["navigation"] = page


def navigation_menu():

    sections = {
        "OVERVIEW": [
            ("Home", "🏠 Home")
        ],

        "DATA ANALYTICS": [
            ("Dataset", "Dataset"),
            ("Performance Analysis", "Performance Analysis"),
            ("Factor Analysis", "Factor Analysis"),
            ("Correlation Analysis", "Correlation Analysis"),
            ("Academic Risk", "Academic Risk")
        ],

        "PREDICTIVE ANALYTICS": [
            ("Prediction", "Student Prediction"),
            ("What-if Analysis", "What-if Analysis"),
            ("Target Score Planner", "Target Score Planner"),
            ("Prediction Explanation", "Prediction Explanation")
        ],

        "PROJECT INFORMATION": [
            ("Model Evaluation", "Model Evaluation"),
            ("About", "About")
        ]
    }

    if "navigation" not in st.session_state:

        st.session_state["navigation"] = "Home"

    for section, pages in sections.items():

        st.sidebar.markdown(
            f'<div class="nav-heading">{section}</div>',
            unsafe_allow_html=True
        )

        for page, label in pages:

            selected = (
                st.session_state["navigation"] == page
            )

            st.sidebar.button(
                label,
                key=f"nav_{page}",
                type="primary" if selected else "secondary",
                use_container_width=True,
                on_click=change_page,
                args=(page,)
            )

    return st.session_state["navigation"]


def show_header():

    st.markdown("""
<div class="app-header">
<h2>Student Performance Analytics</h2>
<p>Explore academic performance, predict examination scores and evaluate possible academic improvement scenarios.</p>
</div>
""", unsafe_allow_html=True)


def sidebar_footer():

    st.sidebar.divider()



def show_footer():

    st.divider()

    st.markdown("""
<div class="app-footer">
Student Performance Analytics and Academic Decision Support System
</div>
""", unsafe_allow_html=True)
