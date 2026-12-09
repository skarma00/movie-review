"""Exploratory Data Analysis (EDA) utilities for CineSense."""

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import CLEANING_REPORT_PATH, EDA_SUMMARY_PATH
from src.preprocessing import load_processed_dataset


def _compute_numeric_stats(series: pd.Series) -> dict[str, float]:
    """Compute descriptive summary statistics for a numeric series."""
    return {
        "mean": round(float(series.mean()), 2),
        "median": round(float(series.median()), 2),
        "std": round(float(series.std()), 2),
        "min": int(series.min()),
        "p95": round(float(series.quantile(0.95)), 2),
        "max": int(series.max()),
    }


def _top_words(texts: pd.Series, top_n: int = 20) -> tuple[list[dict[str, Any]], int]:
    """Count token frequencies and return top_n words along with unique vocabulary size."""
    counter: Counter[str] = Counter()
    for text in texts.dropna():
        counter.update(str(text).split())
    top_items = [{"word": word, "count": int(count)} for word, count in counter.most_common(top_n)]
    return top_items, len(counter)


def compute_eda_summary(
    df: pd.DataFrame,
    cleaning_report: dict[str, Any] | None = None,
    top_n: int = 20,
    output_path: Path = EDA_SUMMARY_PATH,
    save: bool = True,
) -> dict[str, Any]:
    """Compute genuine EDA metrics and distributions from the cleaned dataset."""
    total_rows = int(len(df))
    counts = df["sentiment"].value_counts()
    sentiment_distribution = {
        str(label): {
            "count": int(count),
            "percentage": round(float(count / total_rows * 100), 2) if total_rows else 0.0,
        }
        for label, count in counts.items()
    }

    pos_df = df[df["sentiment"] == "positive"]
    neg_df = df[df["sentiment"] == "negative"]

    top_overall, vocab_overall = _top_words(df["clean_review"], top_n=top_n)
    top_positive, vocab_positive = _top_words(pos_df["clean_review"], top_n=top_n)
    top_negative, vocab_negative = _top_words(neg_df["clean_review"], top_n=top_n)

    summary: dict[str, Any] = {
        "total_clean_reviews": total_rows,
        "cleaning_report": cleaning_report or {},
        "sentiment_distribution": sentiment_distribution,
        "length_stats": {
            "overall": {
                "raw_word_count": _compute_numeric_stats(df["raw_word_count"]),
                "clean_word_count": _compute_numeric_stats(df["clean_word_count"]),
                "raw_char_count": _compute_numeric_stats(df["raw_char_count"]),
            },
            "positive": {
                "raw_word_count": _compute_numeric_stats(pos_df["raw_word_count"]),
                "clean_word_count": _compute_numeric_stats(pos_df["clean_word_count"]),
            },
            "negative": {
                "raw_word_count": _compute_numeric_stats(neg_df["raw_word_count"]),
                "clean_word_count": _compute_numeric_stats(neg_df["clean_word_count"]),
            },
        },
        "vocabulary_stats": {
            "overall_unique_words": int(vocab_overall),
            "positive_unique_words": int(vocab_positive),
            "negative_unique_words": int(vocab_negative),
        },
        "top_words": {
            "overall": top_overall,
            "positive": top_positive,
            "negative": top_negative,
        },
    }

    if save:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def load_eda_summary(path: Path = EDA_SUMMARY_PATH) -> dict[str, Any]:
    """Load the saved EDA summary JSON."""
    if not path.exists():
        raise FileNotFoundError(
            f"EDA summary not found at {path}. Run `python -m src.eda` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    """Load cleaned dataset and cleaning report, then compute and save EDA summary."""
    clean_df = load_processed_dataset()
    cleaning_report = (
        json.loads(CLEANING_REPORT_PATH.read_text(encoding="utf-8"))
        if CLEANING_REPORT_PATH.exists()
        else {}
    )
    summary = compute_eda_summary(clean_df, cleaning_report=cleaning_report, save=True)
    print("EDA Summary Complete:")
    print(f"  Total clean reviews: {summary['total_clean_reviews']}")
    print(f"  Sentiment distribution: {summary['sentiment_distribution']}")
    print(f"  Vocabulary stats: {summary['vocabulary_stats']}")
    print(f"  Saved EDA summary to {EDA_SUMMARY_PATH}")


if __name__ == "__main__":
    main()
