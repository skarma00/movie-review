"""About the model page view for CineSense."""

import pandas as pd
import streamlit as st

from src.config import MODEL_METRICS_PATH
from src.ui.components import render_hero_banner, render_info_card, render_section_header
from src.ui.data_cache import get_cached_model_metrics


def render_about_page() -> None:
    """Render the About the Model educational and technical documentation page."""
    render_hero_banner(
        eyebrow="ARCHITECTURE & ALGORITHM GUIDE",
        title="How CineSense Works Under the Hood",
        subtitle=(
            "A clear walkthrough of the NLP preprocessing pipeline, TF-IDF feature weighting, "
            "and Multinomial Naive Bayes classification powering CineSense."
        ),
        badge_text="Educational & Technical Reference",
    )

    render_section_header(
        "1. The Multinomial Naive Bayes Classifier",
        "Probabilistic text classification grounded in Bayes' Theorem.",
    )
    c1, c2 = st.columns([1.2, 1])
    with c1:
        render_info_card(
            "Bayes' Theorem for Text",
            (
                "Naive Bayes estimates the probability that a review is Positive or Negative given its words. "
                "It assumes words contribute independently given the class ('naive' assumption), multiplying "
                "prior class probability by each word's likelihood with Laplace smoothing (alpha) to handle unseen words."
            ),
            icon="🧮",
        )
    with c2:
        st.latex(r"P(c \mid d) \propto P(c) \prod_{i=1}^{n} P(w_i \mid c)")
        st.caption(
            "Where c is the sentiment class (Positive or Negative) and wᵢ are the TF-IDF weighted n-grams in review d."
        )

    render_section_header(
        "2. TF-IDF & Negation-Aware Preprocessing",
        "Why clean text and n-gram weighting dramatically improve accuracy.",
    )
    p1, p2, p3 = st.columns(3)
    with p1:
        render_info_card(
            "HTML & Noise Removal",
            "Strips IMDB <br /> tags, URLs, and punctuation so formatting artifacts never pollute features.",
            icon="🧼",
        )
    with p2:
        render_info_card(
            "Negation Preservation",
            "Expands contractions (didn't -> did not) and excludes 'not', 'no', and 'never' from stopword removal.",
            icon="🚫",
        )
    with p3:
        render_info_card(
            "Unigrams + Bigrams",
            "Extracts both single words ('masterpiece') and two-word phrases ('waste time', 'not good') using sublinear TF-IDF.",
            icon="🔗",
        )

    if MODEL_METRICS_PATH.is_file():
        metrics = get_cached_model_metrics()
        hyper = metrics.get("hyperparameters", {})
        render_section_header(
            "3. Active Model Configuration",
            "Actual hyperparameters and vocabulary size read from the trained artifact.",
        )
        config_rows = [
            {"Parameter": "Vectorizer", "Value": str(hyper.get("vectorizer", "TfidfVectorizer"))},
            {"Parameter": "N-gram Range", "Value": str(tuple(hyper.get("ngram_range", [1, 2])))},
            {"Parameter": "Max Features", "Value": f"{hyper.get('max_features', 50000):,}"},
            {"Parameter": "Learned Vocabulary Size", "Value": f"{metrics.get('vocabulary_size', 0):,}"},
            {"Parameter": "Min Document Frequency (min_df)", "Value": str(hyper.get("min_df", 2))},
            {"Parameter": "Sublinear TF Scaling", "Value": str(hyper.get("sublinear_tf", True))},
            {"Parameter": "Classifier", "Value": str(hyper.get("classifier", "MultinomialNB"))},
            {"Parameter": "Laplace Smoothing (alpha)", "Value": str(hyper.get("alpha", 1.0))},
        ]
        st.dataframe(pd.DataFrame(config_rows), width="stretch", hide_index=True)

    render_section_header(
        "4. Technology Stack",
        "Core open-source Python libraries used across CineSense.",
    )
    t1, t2, t3 = st.columns(3)
    with t1:
        render_info_card("Frontend & Visuals", "Streamlit + Plotly for responsive dark-themed interactive analytics.", icon="🎨")
    with t2:
        render_info_card("ML & NLP Engine", "Scikit-learn (TF-IDF, MultinomialNB), NLTK, Pandas, and NumPy.", icon="⚙️")
    with t3:
        render_info_card("Model Persistence", "Joblib serialization for fast, zero-retraining inference.", icon="💾")
