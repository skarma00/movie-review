"""CineSense — Main Streamlit Application Entry Point & Navigation Router."""

import streamlit as st

from src.config import (
    APP_NAME,
    APP_TITLE,
    EDA_SUMMARY_PATH,
    MODEL_METRICS_PATH,
    MODEL_PIPELINE_PATH,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PROCESSED_DATASET_PATH,
    RAW_DATA_DIR,
)
from src.ui.components import render_sidebar_brand, render_sidebar_footer
from src.ui.pages.about import render_about_page
from src.ui.pages.batch_review import render_batch_review_page
from src.ui.pages.home import render_home_page
from src.ui.pages.performance import render_performance_page
from src.ui.pages.single_review import render_single_review_page
from src.ui.theme import inject_cinematic_theme

PAGE_NAMES = {
    "home": "Home Dashboard",
    "single": "Single Review Analysis",
    "batch": "Batch Review Analysis",
    "performance": "Model Performance",
    "about": "About the Model",
}


def check_environment() -> dict[str, bool]:
    """Verify that core project directories, data artifacts, and model files exist."""
    return {
        "data/raw": RAW_DATA_DIR.is_dir(),
        "data/processed": PROCESSED_DATA_DIR.is_dir(),
        "models": MODELS_DIR.is_dir(),
        "clean_dataset": PROCESSED_DATASET_PATH.is_file(),
        "eda_summary": EDA_SUMMARY_PATH.is_file(),
        "model_pipeline": MODEL_PIPELINE_PATH.is_file(),
        "model_metrics": MODEL_METRICS_PATH.is_file(),
    }


def main() -> None:
    """Configure page theme, sidebar navigation, and active page view."""
    st.set_page_config(
        page_title=f"{APP_NAME} | {APP_TITLE}",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_cinematic_theme()

    render_sidebar_brand()
    if "nav_radio" not in st.session_state:
        st.session_state["nav_radio"] = PAGE_NAMES["home"]

    selected_page = st.sidebar.radio(
        "Navigation",
        options=list(PAGE_NAMES.values()),
        key="nav_radio",
        label_visibility="collapsed",
    )
    render_sidebar_footer()

    if selected_page == PAGE_NAMES["home"]:
        render_home_page(PAGE_NAMES)
    elif selected_page == PAGE_NAMES["single"]:
        render_single_review_page()
    elif selected_page == PAGE_NAMES["batch"]:
        render_batch_review_page()
    elif selected_page == PAGE_NAMES["performance"]:
        render_performance_page()
    elif selected_page == PAGE_NAMES["about"]:
        render_about_page()


if __name__ == "__main__":
    main()
