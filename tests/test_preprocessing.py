"""Unit tests for dataset inspection, text cleaning, and preprocessing."""

import unittest

import pandas as pd

from src.data_loader import inspect_raw_dataset
from src.preprocessing import (
    clean_review_text,
    get_stopwords,
    normalize_sentiment_labels,
    preprocess_dataset,
)


class TestPreprocessing(unittest.TestCase):
    """Verify text cleaning, negation preservation, and DataFrame preprocessing."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.stop_words = get_stopwords()

    def test_clean_review_strips_html_urls_and_preserves_negation(self) -> None:
        raw = "I didn't enjoy <br /><br /> this film! Visit https://imdb.com 10/10? NO, never!"
        cleaned = clean_review_text(raw, self.stop_words)
        tokens = cleaned.split()
        self.assertIn("not", tokens)
        self.assertIn("no", tokens)
        self.assertIn("never", tokens)
        self.assertNotIn("br", tokens)
        self.assertNotIn("http", cleaned)

    def test_clean_review_handles_non_string_and_punctuation(self) -> None:
        self.assertEqual(clean_review_text(None, self.stop_words), "")
        self.assertEqual(clean_review_text("", self.stop_words), "")
        self.assertEqual(clean_review_text("12345 !@# $%^", self.stop_words), "")

    def test_normalize_sentiment_labels_filters_invalid_rows(self) -> None:
        df = pd.DataFrame(
            {
                "review": ["a", "b", "c"],
                "sentiment": [" Positive ", "NEGATIVE", "neutral"],
            }
        )
        normalized = normalize_sentiment_labels(df)
        self.assertEqual(len(normalized), 2)
        self.assertEqual(normalized["label"].tolist(), [1, 0])

    def test_preprocess_dataset_removes_nulls_blanks_and_duplicates(self) -> None:
        raw_df = pd.DataFrame(
            {
                "review": [
                    "Great movie with brilliant acting!",
                    "Great movie with brilliant acting!",
                    None,
                    "   ",
                    "12345 !!!",
                    "Terrible waste of time.",
                ],
                "sentiment": ["positive", "positive", "negative", "positive", "negative", "negative"],
                "label": [1, 1, 0, 1, 0, 0],
            }
        )
        clean_df, report = preprocess_dataset(raw_df, save=False)
        self.assertEqual(report["raw_rows"], 6)
        self.assertEqual(report["missing_reviews_removed"], 1)
        self.assertEqual(report["blank_reviews_removed"], 1)
        self.assertEqual(report["duplicate_reviews_removed"], 1)
        self.assertEqual(report["empty_after_cleaning_removed"], 1)
        self.assertEqual(report["final_clean_rows"], 2)
        self.assertEqual(len(clean_df), 2)

    def test_inspect_raw_dataset_summary(self) -> None:
        raw_df = pd.DataFrame(
            {
                "review": ["Film A", "Film A", None],
                "sentiment": ["positive", "positive", "negative"],
                "label": [1, 1, 0],
                "split": ["train", "train", "test"],
            }
        )
        summary = inspect_raw_dataset(raw_df)
        self.assertEqual(summary["row_count"], 3)
        self.assertEqual(summary["duplicate_reviews"], 1)
        self.assertEqual(summary["missing_values"]["review"], 1)


if __name__ == "__main__":
    unittest.main()
