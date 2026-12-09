"""Home dashboard page for CineSense."""

from typing import Callable

import streamlit as st

from src.config import EDA_SUMMARY_PATH, MODEL_METRICS_PATH, MODEL_PIPELINE_PATH
from src.ui.components import (
    render_hero_banner,
    render_info_card,
    render_kpi_row,
    render_section_header,
)
from src.ui.data_cache import get_cached_eda_summary, get_cached_model_metrics


def _navigate_to(page_name: str) -> None:
    """Callback to switch the active sidebar navigation page safely."""
    st.session_state["nav_radio"] = page_name


def render_home_page(page_names: dict[str, str], on_navigate: Callable[[str], None] = _navigate_to) -> None:
    """Render the CineSense Home Dashboard."""
    render_hero_banner(
        eyebrow="AIML MICROPROJECT • STREAMING SENTIMENT ANALYTICS",
        title="CineSense: Movie Review Sentiment Intelligence",
        subtitle=(
            "Analyze audience reviews in real time using TF-IDF feature extraction "
            "and Multinomial Naive Bayes trained on 49,582 deduplicated IMDB movie reviews."
        ),
        badge_text="Multinomial Naive Bayes • TF-IDF (Unigrams + Bigrams)",
    )

    eda_ready = EDA_SUMMARY_PATH.is_file()
    model_ready = MODEL_METRICS_PATH.is_file() and MODEL_PIPELINE_PATH.is_file()

    if eda_ready and model_ready:
        eda = get_cached_eda_summary()
        metrics = get_cached_model_metrics()
        split_info = metrics.get("dataset_split", {})

        render_kpi_row(
            [
                {
                    "label": "Clean IMDB Reviews",
                    "value": f"{eda.get('total_clean_reviews', 0):,}",
                    "note": "Deduplicated from 50,000 raw reviews",
                    "accent": "gold",
                },
                {
                    "label": "Test Accuracy",
                    "value": f"{metrics['accuracy'] * 100:.2f}%",
                    "note": f"Evaluated on {split_info.get('test_samples', 0):,} unseen reviews",
                    "accent": "green",
                },
                {
                    "label": "ROC-AUC Score",
                    "value": f"{metrics['roc_auc']:.4f}",
                    "note": f"F1-Score: {metrics['f1_score'] * 100:.2f}%",
                    "accent": "red",
                },
                {
                    "label": "TF-IDF Vocabulary",
                    "value": f"{metrics.get('vocabulary_size', 0):,}",
                    "note": "Top unigram & bigram features",
                    "accent": "gold",
                },
            ]
        )
    else:
        st.warning("Dataset or model artifacts are missing. Run Phases 2 and 3 pipelines first.")

    render_section_header(
        "End-to-End Machine Learning Pipeline",
        "How CineSense transforms raw audience text into calibrated sentiment predictions.",
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_info_card(
            "1. Raw Corpus",
            "50,000 authentic IMDB movie reviews balanced evenly across positive and negative ratings.",
            icon="🎞️",
        )
    with c2:
        render_info_card(
            "2. NLP Cleaning",
            "Removes HTML tags, URLs, and noise while keeping negation cues like 'not' and 'never'.",
            icon="🧹",
        )
    with c3:
        render_info_card(
            "3. TF-IDF Features",
            "Weights informative words and two-word phrases across a 50,000-term vocabulary.",
            icon="📐",
        )
    with c4:
        render_info_card(
            "4. Naive Bayes",
            "Computes posterior probabilities for Positive vs. Negative sentiment in milliseconds.",
            icon="🧠",
        )

    render_section_header(
        "Explore CineSense Workspaces",
        "Jump directly to any module using the quick-launch cards below or the left sidebar.",
    )

    n1, n2 = st.columns(2)
    with n1:
        render_info_card(
            "Single Review Analysis",
            "Analyze individual movie reviews with input validation, calibrated probabilities, and word-level sentiment signals.",
            icon="✍️",
        )
        st.button(
            "Open Single Review Analysis",
            key="home_nav_single",
            on_click=on_navigate,
            args=(page_names["single"],),
            width="stretch",
        )

        render_info_card(
            "Model Performance",
            "Review real test-set metrics, confusion matrix heatmap, classification report, ROC-AUC curve, and dataset distributions.",
            icon="📊",
        )
        st.button(
            "Open Model Performance",
            key="home_nav_perf",
            on_click=on_navigate,
            args=(page_names["performance"],),
            width="stretch",
        )

    with n2:
        render_info_card(
            "Batch Review Analysis",
            "Upload CSV files, choose the review column, score hundreds of reviews at once, and export analyzed results.",
            icon="📁",
        )
        st.button(
            "Open Batch Review Analysis",
            key="home_nav_batch",
            on_click=on_navigate,
            args=(page_names["batch"],),
            width="stretch",
        )

        render_info_card(
            "About the Model",
            "Learn how TF-IDF and Multinomial Naive Bayes work mathematically, plus view the live model configuration.",
            icon="📘",
        )
        st.button(
            "Open About the Model",
            key="home_nav_about",
            on_click=on_navigate,
            args=(page_names["about"],),
            width="stretch",
        )
