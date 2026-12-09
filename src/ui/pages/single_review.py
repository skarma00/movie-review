"""Single review analysis page with live Naive Bayes sentiment prediction."""

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import MODEL_PIPELINE_PATH
from src.predictor import ReviewValidationError, predict_single_review
from src.ui.components import render_hero_banner, render_kpi_row, render_section_header
from src.ui.data_cache import get_cached_pipeline, get_cached_stopwords
from src.ui.theme import NEGATIVE_RED, POSITIVE_GREEN, TEXT_PRIMARY, style_plotly_figure

SAMPLE_REVIEWS = {
    "positive": (
        "An extraordinary sci-fi masterpiece! The cinematography is breathtaking, "
        "the musical score elevates every scene, and the lead performances feel deeply authentic. "
        "One of the finest films I have watched in years."
    ),
    "negative": (
        "What a boring and predictable waste of time. The dialogue felt stiff, "
        "the pacing dragged endlessly, and the terrible ending ruined any remaining interest."
    ),
    "negation": (
        "The trailer looked promising and the visuals were decent, but the story was not good "
        "and the characters didn't connect with the audience at all."
    ),
}


def _set_review_text(text: str) -> None:
    """Callback to populate or clear the review input box safely."""
    st.session_state["single_review_input"] = text


def _build_probability_chart(pos_prob: float, neg_prob: float) -> go.Figure:
    """Create a horizontal probability bar chart for Positive vs. Negative scores."""
    pos_pct = round(pos_prob * 100, 2)
    neg_pct = round(neg_prob * 100, 2)
    fig = go.Figure(
        data=[
            go.Bar(
                x=[pos_pct, neg_pct],
                y=["Positive", "Negative"],
                orientation="h",
                marker=dict(color=[POSITIVE_GREEN, NEGATIVE_RED]),
                text=[f"{pos_pct:.2f}%", f"{neg_pct:.2f}%"],
                textposition="auto",
                textfont=dict(color=TEXT_PRIMARY, size=14),
            )
        ]
    )
    fig.update_layout(
        title="Sentiment Probability Distribution (%)",
        xaxis=dict(range=[0, 105], title="Probability (%)"),
        yaxis=dict(autorange="reversed"),
        showlegend=False,
    )
    return style_plotly_figure(fig, height=250)


def _render_prediction_card(result: dict[str, Any]) -> None:
    """Render a clean sentiment verdict card, probabilities, and signals."""
    is_positive = result["sentiment"] == "Positive"
    accent_color = POSITIVE_GREEN if is_positive else NEGATIVE_RED
    verdict_title = "POSITIVE SENTIMENT" if is_positive else "NEGATIVE SENTIMENT"
    confidence_pct = result["confidence"] * 100
    pos_pct = result["positive_probability"] * 100
    neg_pct = result["negative_probability"] * 100

    st.markdown(
        f"""
        <div style="
            background-color: #161920;
            border: 1px solid #262B36;
            border-left: 4px solid {accent_color};
            border-radius: 8px;
            padding: 1.15rem 1.4rem;
            margin: 0.9rem 0 1.1rem 0;
        ">
            <div style="font-size: 0.74rem; font-weight: 600; letter-spacing: 0.08em; color: {accent_color};">
                MODEL VERDICT
            </div>
            <div style="font-size: 1.65rem; font-weight: 700; color: #F1F3F5; margin-top: 0.2rem;">
                {html.escape(verdict_title)}
            </div>
            <div style="font-size: 0.94rem; color: #9CA3AF; margin-top: 0.3rem;">
                Confidence: <strong style="color: {accent_color};">{confidence_pct:.2f}%</strong>
                &nbsp;&bull;&nbsp; {result['clean_word_count']} analyzable tokens from {result['raw_word_count']} words
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_kpi_row(
        [
            {
                "label": "Positive Probability",
                "value": f"{pos_pct:.2f}%",
                "note": "Likelihood review is favorable",
                "accent": "green",
            },
            {
                "label": "Negative Probability",
                "value": f"{neg_pct:.2f}%",
                "note": "Likelihood review is unfavorable",
                "accent": "red",
            },
            {
                "label": "Matched Vocabulary",
                "value": f"{result['matched_vocabulary_terms']:,}",
                "note": "TF-IDF n-grams recognized",
                "accent": "gold",
            },
        ]
    )

    st.plotly_chart(
        _build_probability_chart(result["positive_probability"], result["negative_probability"]),
        width="stretch",
    )

    if result["matched_vocabulary_terms"] == 0:
        st.warning(
            "None of the words in this review matched the trained IMDB vocabulary, "
            "so the model relied purely on the dataset's baseline class probability."
        )

    with st.expander("Inspect Preprocessed Text & Key Sentiment Signals", expanded=True):
        st.markdown("**Cleaned Text Passed to TF-IDF:**")
        st.code(result["cleaned_text"], language=None)

        if result["top_signals"]:
            st.markdown("**Top Contributing Words / Phrases in This Review:**")
            signals_df = pd.DataFrame(result["top_signals"])
            signals_df.columns = ["Term / Bigram", "Weighted Log-Odds Score", "Sentiment Pull"]
            st.dataframe(signals_df, width="stretch", hide_index=True)


def render_single_review_page() -> None:
    """Render the interactive Single Review Analysis page."""
    render_hero_banner(
        eyebrow="SINGLE REVIEW STUDIO",
        title="Single Movie Review Analysis",
        subtitle=(
            "Enter any movie review below—or load one of the quick sample reviews—to classify "
            "its sentiment and inspect Naive Bayes probability scores in real time."
        ),
        badge_text="Live Inference Active • Multinomial Naive Bayes",
    )

    if not MODEL_PIPELINE_PATH.is_file():
        st.error(
            "Trained model pipeline not found at `models/cinesense_nb_pipeline.joblib`. "
            "Run `python -m src.model` to train and save the model before predicting."
        )
        return

    if "single_review_input" not in st.session_state:
        st.session_state["single_review_input"] = ""

    render_section_header(
        "Try Quick Examples or Write Your Own Review",
        "Test positive reviews, negative critiques, or tricky negations like 'not good'.",
    )

    b1, b2, b3, b4 = st.columns(4)
    b1.button(
        "Sample: Positive",
        key="sample_pos_btn",
        on_click=_set_review_text,
        args=(SAMPLE_REVIEWS["positive"],),
        width="stretch",
    )
    b2.button(
        "Sample: Negative",
        key="sample_neg_btn",
        on_click=_set_review_text,
        args=(SAMPLE_REVIEWS["negative"],),
        width="stretch",
    )
    b3.button(
        "Sample: Negation",
        key="sample_negation_btn",
        on_click=_set_review_text,
        args=(SAMPLE_REVIEWS["negation"],),
        width="stretch",
    )
    b4.button(
        "Clear Text",
        key="clear_review_btn",
        on_click=_set_review_text,
        args=("",),
        width="stretch",
    )

    review_text = st.text_area(
        "Movie Review Text",
        key="single_review_input",
        height=170,
        placeholder="Example: The cinematography was stunning and the performances kept me hooked from start to finish...",
    )

    analyze_clicked = st.button("Analyze Sentiment", key="analyze_single_btn")

    if analyze_clicked:
        try:
            pipeline = get_cached_pipeline()
            stop_words = get_cached_stopwords()
            result = predict_single_review(review_text, pipeline=pipeline, stop_words=stop_words)
            _render_prediction_card(result)
        except ReviewValidationError as exc:
            st.warning(str(exc))
        except FileNotFoundError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"An unexpected error occurred during prediction: {exc}")
