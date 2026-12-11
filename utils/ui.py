
import streamlit as st
from pathlib import Path


project_folder = Path(__file__).resolve().parent.parent


# Load external CSS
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


# Sidebar branding
def sidebar_brand():

    st.sidebar.markdown(
        """
<div class="brand-title">Student Analytics</div>
<div class="brand-subtitle">Performance Analysis &amp; Prediction</div>
        """,
        unsafe_allow_html=True
    )


# Application header
def show_header():

    st.markdown(
        """
<div class="app-header">
<h2>Student Performance Intelligence</h2>
<p>Analyze academic data, explore performance factors and predict examination scores.</p>
</div>
        """,
        unsafe_allow_html=True
    )


# Sidebar footer
def sidebar_footer():

    st.sidebar.divider()

    st.sidebar.markdown("**Developed by Sharath**")

    st.sidebar.caption("CSE - Data Science")

    st.sidebar.caption("Version 2.0")


# Application footer
def show_footer():

    st.divider()

    st.markdown(
        """
<div class="app-footer">
Student Performance Analysis and Prediction System
<br>
Developed by Sharath | Version 2.0
<br>
Educational Data Science Project
</div>
        """,
        unsafe_allow_html=True
    )
