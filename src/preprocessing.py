"""Text cleaning, label preparation, and dataset preprocessing for CineSense."""

import html
import json
import re
from pathlib import Path
from typing import Any

import nltk
import pandas as pd
from nltk.corpus import stopwords

from src.config import (
    CLEANING_REPORT_PATH,
    NLTK_DATA_DIR,
    PROCESSED_DATASET_PATH,
)
from src.data_loader import load_raw_dataset

NEGATION_WORDS = frozenset(
    {
        "no",
        "nor",
        "not",
        "never",
        "neither",
        "cannot",
        "without",
        "hardly",
        "barely",
        "scarcely",
    }
)

HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")

CONTRACTION_REPLACEMENTS = (
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bcan't\b"), "cannot"),
    (re.compile(r"\bshan't\b"), "shall not"),
    (re.compile(r"n't\b"), " not"),
    (re.compile(r"'re\b"), " are"),
    (re.compile(r"'ve\b"), " have"),
    (re.compile(r"'ll\b"), " will"),
    (re.compile(r"'m\b"), " am"),
    (re.compile(r"'d\b"), " would"),
    (re.compile(r"'s\b"), " "),
)


def configure_nltk_path() -> None:
    """Ensure the project-local NLTK data directory is registered."""
    nltk_dir_str = str(NLTK_DATA_DIR)
    if nltk_dir_str not in nltk.data.path:
        nltk.data.path.insert(0, nltk_dir_str)


def get_stopwords() -> frozenset[str]:
    """Load English stopwords while preserving negation words critical for sentiment."""
    configure_nltk_path()
    try:
        base_words = set(stopwords.words("english"))
    except LookupError:
        NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)
        nltk.download("stopwords", download_dir=str(NLTK_DATA_DIR), quiet=True)
        base_words = set(stopwords.words("english"))
    return frozenset(base_words - NEGATION_WORDS)


def normalize_contractions(text: str) -> str:
    """Expand common English contractions so negations like n't are retained."""
    for pattern, replacement in CONTRACTION_REPLACEMENTS:
        text = pattern.sub(replacement, text)
    return text


def clean_review_text(text: Any, stop_words: frozenset[str] | None = None) -> str:
    """Clean a single movie review into normalized, stopword-filtered text."""
    if not isinstance(text, str):
        return ""

    cleaned = html.unescape(text)
    cleaned = HTML_TAG_PATTERN.sub(" ", cleaned)
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = cleaned.lower()
    cleaned = normalize_contractions(cleaned)
    cleaned = NON_ALPHA_PATTERN.sub(" ", cleaned)
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()

    if not cleaned:
        return ""

    tokens = cleaned.split()
    if stop_words is not None:
        tokens = [tok for tok in tokens if tok not in stop_words and len(tok) > 1]
    else:
        tokens = [tok for tok in tokens if len(tok) > 1]
    return " ".join(tokens)


def normalize_sentiment_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure consistent string sentiment ('positive'/'negative') and numeric label (1/0)."""
    result = df.copy()
    if "sentiment" in result.columns:
        result["sentiment"] = result["sentiment"].astype(str).str.strip().str.lower()
        result = result[result["sentiment"].isin(["positive", "negative"])]
        result["label"] = result["sentiment"].map({"positive": 1, "negative": 0})
    elif "label" in result.columns:
        result["label"] = pd.to_numeric(result["label"], errors="coerce")
        result = result[result["label"].isin([0, 1])]
        result["label"] = result["label"].astype(int)
        result["sentiment"] = result["label"].map({1: "positive", 0: "negative"})
    else:
        raise ValueError("Dataset must contain either a 'sentiment' or 'label' column.")
    return result


def preprocess_dataset(
    raw_df: pd.DataFrame,
    output_path: Path = PROCESSED_DATASET_PATH,
    report_path: Path = CLEANING_REPORT_PATH,
    save: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean the raw dataset, remove nulls/duplicates, and compute length metadata."""
    raw_rows = int(len(raw_df))
    working = raw_df.copy()

    # Drop missing or blank raw reviews
    missing_review_count = int(working["review"].isna().sum())
    working = working.dropna(subset=["review"])
    working["review"] = working["review"].astype(str)
    blank_review_count = int((working["review"].str.strip() == "").sum())
    working = working[working["review"].str.strip() != ""]

    # Normalize and validate labels
    before_label_filter = len(working)
    working = normalize_sentiment_labels(working)
    invalid_label_count = int(before_label_filter - len(working))

    # Remove duplicate raw reviews
    before_dedup = len(working)
    working = working.drop_duplicates(subset=["review"], keep="first").reset_index(drop=True)
    duplicate_count = int(before_dedup - len(working))

    # Clean text
    stop_words = get_stopwords()
    working["clean_review"] = working["review"].map(lambda txt: clean_review_text(txt, stop_words))

    # Drop any reviews that became empty after cleaning
    empty_after_clean = int((working["clean_review"].str.strip() == "").sum())
    working = working[working["clean_review"].str.strip() != ""].reset_index(drop=True)

    # Compute review length features for EDA
    working["raw_word_count"] = working["review"].str.split().str.len().astype(int)
    working["clean_word_count"] = working["clean_review"].str.split().str.len().astype(int)
    working["raw_char_count"] = working["review"].str.len().astype(int)
    working["clean_char_count"] = working["clean_review"].str.len().astype(int)

    columns_order = [
        col
        for col in [
            "review",
            "clean_review",
            "sentiment",
            "label",
            "split",
            "raw_word_count",
            "clean_word_count",
            "raw_char_count",
            "clean_char_count",
        ]
        if col in working.columns
    ]
    clean_df = working[columns_order]

    report: dict[str, Any] = {
        "raw_rows": raw_rows,
        "missing_reviews_removed": missing_review_count,
        "blank_reviews_removed": blank_review_count,
        "invalid_labels_removed": invalid_label_count,
        "duplicate_reviews_removed": duplicate_count,
        "empty_after_cleaning_removed": empty_after_clean,
        "final_clean_rows": int(len(clean_df)),
        "sentiment_counts": {
            str(k): int(v) for k, v in clean_df["sentiment"].value_counts().items()
        },
    }

    if save:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        clean_df.to_csv(output_path, index=False)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return clean_df, report


def load_processed_dataset(path: Path = PROCESSED_DATASET_PATH) -> pd.DataFrame:
    """Load the preprocessed dataset CSV."""
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {path}. Run `python -m src.preprocessing` first."
        )
    return pd.read_csv(path)


def main() -> None:
    """Run the full Phase 2 preprocessing pipeline from raw CSV to clean CSV."""
    raw_df = load_raw_dataset()
    clean_df, report = preprocess_dataset(raw_df, save=True)
    print("Preprocessing Complete:")
    print(json.dumps(report, indent=2))
    print(f"Saved cleaned dataset ({len(clean_df)} rows) to {PROCESSED_DATASET_PATH}")


if __name__ == "__main__":
    main()
