"""Sentiment prediction and input validation utilities for CineSense."""

from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.model import load_model_pipeline
from src.preprocessing import clean_review_text, get_stopwords

MAX_REVIEW_CHARS = 25000


class ReviewValidationError(ValueError):
    """Raised when a user-submitted movie review fails input validation."""


def validate_and_clean_review(
    raw_text: Any,
    stop_words: frozenset[str] | None = None,
) -> tuple[str, str]:
    """Validate raw review input and return (normalized_raw, cleaned_text)."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ReviewValidationError("Please enter a movie review before running analysis.")

    stripped = raw_text.strip()
    if len(stripped) > MAX_REVIEW_CHARS:
        raise ReviewValidationError(
            f"Review is too long ({len(stripped):,} characters). "
            f"Please keep single reviews under {MAX_REVIEW_CHARS:,} characters."
        )

    words_filter = stop_words if stop_words is not None else get_stopwords()
    cleaned = clean_review_text(stripped, words_filter)
    if not cleaned:
        raise ReviewValidationError(
            "No analyzable words remained after removing punctuation, numbers, and filler words. "
            "Please enter a review with descriptive English words."
        )

    return stripped, cleaned


def _extract_review_signals(
    pipeline: Pipeline,
    cleaned_text: str,
    top_k: int = 6,
) -> tuple[int, list[dict[str, Any]]]:
    """Identify vocabulary match count and strongest positive/negative terms in the review."""
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]

    tfidf_vec = vectorizer.transform([cleaned_text])
    nonzero_cols = tfidf_vec.nonzero()[1]
    matched_count = int(len(nonzero_cols))
    if matched_count == 0:
        return 0, []

    classes = list(classifier.classes_)
    pos_idx = classes.index(1)
    neg_idx = classes.index(0)
    log_odds = classifier.feature_log_prob_[pos_idx] - classifier.feature_log_prob_[neg_idx]

    feature_names = vectorizer.get_feature_names_out()
    weights = tfidf_vec.toarray()[0]

    signals = []
    for col in nonzero_cols:
        contribution = float(weights[col] * log_odds[col])
        signals.append(
            {
                "term": str(feature_names[col]),
                "contribution": round(contribution, 4),
                "direction": "Positive" if contribution >= 0 else "Negative",
            }
        )

    signals.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    return matched_count, signals[:top_k]


def predict_single_review(
    raw_text: Any,
    pipeline: Pipeline | None = None,
    stop_words: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Validate, clean, and classify a single movie review with probabilities."""
    normalized_raw, cleaned = validate_and_clean_review(raw_text, stop_words=stop_words)
    active_pipeline = pipeline if pipeline is not None else load_model_pipeline()

    probs = active_pipeline.predict_proba([cleaned])[0]
    classes = list(active_pipeline.classes_)
    pos_prob = float(probs[classes.index(1)])
    neg_prob = float(probs[classes.index(0)])

    predicted_label = 1 if pos_prob >= neg_prob else 0
    sentiment = "Positive" if predicted_label == 1 else "Negative"
    confidence = max(pos_prob, neg_prob)

    matched_terms, top_signals = _extract_review_signals(active_pipeline, cleaned)

    return {
        "sentiment": sentiment,
        "label": predicted_label,
        "positive_probability": round(pos_prob, 6),
        "negative_probability": round(neg_prob, 6),
        "confidence": round(confidence, 6),
        "raw_word_count": len(normalized_raw.split()),
        "clean_word_count": len(cleaned.split()),
        "cleaned_text": cleaned,
        "matched_vocabulary_terms": matched_terms,
        "top_signals": top_signals,
    }


def read_uploaded_csv(file_bytes: bytes) -> pd.DataFrame:
    """Parse uploaded CSV bytes with UTF-8/Latin-1 fallback and validation."""
    if not file_bytes:
        raise ReviewValidationError("The uploaded CSV file is empty.")

    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(BytesIO(file_bytes), encoding=encoding)
            if df.empty or len(df.columns) == 0:
                raise ReviewValidationError("The uploaded CSV contains no rows or columns.")
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise ReviewValidationError("The uploaded CSV file contains no data.") from exc
        except pd.errors.ParserError as exc:
            raise ReviewValidationError(f"Could not parse the CSV file: {exc}") from exc

    raise ReviewValidationError(f"Unable to decode the CSV file encoding: {last_error}")


def predict_batch_reviews(
    df: pd.DataFrame,
    review_column: str,
    pipeline: Pipeline | None = None,
    stop_words: frozenset[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run batch sentiment prediction across a selected DataFrame column."""
    if df.empty:
        raise ReviewValidationError("The uploaded dataset contains zero rows.")
    if review_column not in df.columns:
        raise ReviewValidationError(f"Selected column '{review_column}' was not found in the CSV.")

    words_filter = stop_words if stop_words is not None else get_stopwords()
    active_pipeline = pipeline if pipeline is not None else load_model_pipeline()

    result_df = df.copy()
    raw_series = result_df[review_column].fillna("").astype(str)
    cleaned_series = raw_series.map(lambda txt: clean_review_text(txt, words_filter))

    valid_mask = cleaned_series.str.strip() != ""
    valid_texts = cleaned_series[valid_mask].tolist()

    if not valid_texts:
        raise ReviewValidationError(
            f"Column '{review_column}' contains no analyzable English text after cleaning. "
            "Please select a column containing movie reviews."
        )

    probs = active_pipeline.predict_proba(valid_texts)
    classes = list(active_pipeline.classes_)
    pos_col = classes.index(1)
    neg_col = classes.index(0)

    pos_probs = probs[:, pos_col]
    neg_probs = probs[:, neg_col]
    sentiments = np.where(pos_probs >= neg_probs, "Positive", "Negative")
    confidences = np.maximum(pos_probs, neg_probs)

    result_df["cleaned_review"] = cleaned_series
    result_df["predicted_sentiment"] = "Invalid / Empty"
    result_df["positive_probability"] = np.nan
    result_df["negative_probability"] = np.nan
    result_df["confidence_pct"] = np.nan

    result_df.loc[valid_mask, "predicted_sentiment"] = sentiments
    result_df.loc[valid_mask, "positive_probability"] = np.round(pos_probs, 4)
    result_df.loc[valid_mask, "negative_probability"] = np.round(neg_probs, 4)
    result_df.loc[valid_mask, "confidence_pct"] = np.round(confidences * 100, 2)

    analyzed_rows = int(valid_mask.sum())
    total_rows = int(len(result_df))
    skipped_rows = total_rows - analyzed_rows
    pos_count = int((result_df["predicted_sentiment"] == "Positive").sum())
    neg_count = int((result_df["predicted_sentiment"] == "Negative").sum())

    summary = {
        "total_rows": total_rows,
        "analyzed_rows": analyzed_rows,
        "skipped_rows": skipped_rows,
        "positive_count": pos_count,
        "negative_count": neg_count,
        "positive_pct": round(pos_count / analyzed_rows * 100, 2) if analyzed_rows else 0.0,
        "negative_pct": round(neg_count / analyzed_rows * 100, 2) if analyzed_rows else 0.0,
        "avg_confidence_pct": round(float(np.mean(confidences) * 100), 2),
    }
    return result_df, summary
