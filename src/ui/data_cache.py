"""Shared Streamlit resource and data cache loaders for CineSense UI pages."""

from typing import Any

import pandas as pd
import streamlit as st

from src.config import PROCESSED_DATASET_PATH
from src.eda import load_eda_summary
from src.model import load_model_metrics, load_model_pipeline
from src.preprocessing import get_stopwords


@st.cache_resource(show_spinner=False)
def get_cached_pipeline():
    """Load and cache the trained Joblib TF-IDF + MultinomialNB pipeline."""
    return load_model_pipeline()


@st.cache_data(show_spinner=False)
def get_cached_stopwords() -> frozenset[str]:
    """Load and cache negation-safe English stopwords."""
    return get_stopwords()


@st.cache_data(show_spinner=False)
def get_cached_model_metrics() -> dict[str, Any]:
    """Load and cache model evaluation metrics JSON."""
    return load_model_metrics()


@st.cache_data(show_spinner=False)
def get_cached_eda_summary() -> dict[str, Any]:
    """Load and cache EDA summary JSON."""
    return load_eda_summary()


@st.cache_data(show_spinner=False)
def get_cached_length_df() -> pd.DataFrame:
    """Load only the sentiment and clean_word_count columns in chunks to minimize peak memory."""
    if not PROCESSED_DATASET_PATH.is_file():
        raise FileNotFoundError(f"Processed dataset not found at {PROCESSED_DATASET_PATH}.")
    chunks = pd.read_csv(
        PROCESSED_DATASET_PATH,
        usecols=["sentiment", "clean_word_count"],
        chunksize=10000,
    )
    return pd.concat(chunks, ignore_index=True)
