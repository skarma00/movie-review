"""Unit and integration tests for Naive Bayes model artifacts and predictors."""

import unittest

import pandas as pd

from src.config import MODEL_METRICS_PATH, MODEL_PIPELINE_PATH
from src.model import load_model_metrics, load_model_pipeline
from src.predictor import (
    MAX_REVIEW_CHARS,
    ReviewValidationError,
    predict_batch_reviews,
    predict_single_review,
    read_uploaded_csv,
)
from src.preprocessing import get_stopwords


class TestModelAndPredictor(unittest.TestCase):
    """Verify saved model artifacts, single inference, and batch CSV scoring."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = load_model_pipeline()
        cls.metrics = load_model_metrics()
        cls.stop_words = get_stopwords()

    def test_saved_model_artifacts_and_metrics_integrity(self) -> None:
        self.assertTrue(MODEL_PIPELINE_PATH.is_file())
        self.assertTrue(MODEL_METRICS_PATH.is_file())
        self.assertGreaterEqual(self.metrics["accuracy"], 0.85)
        self.assertGreaterEqual(self.metrics["roc_auc"], 0.90)
        cm_total = sum(sum(row) for row in self.metrics["confusion_matrix"])
        self.assertEqual(cm_total, self.metrics["dataset_split"]["test_samples"])

    def test_single_review_validation_rejects_bad_inputs(self) -> None:
        invalid_inputs = [
            "",
            "   \n\t ",
            None,
            12345,
            "12345 !@#$ ???",
            "the and or of",
            "a" * (MAX_REVIEW_CHARS + 1),
        ]
        for bad in invalid_inputs:
            with self.assertRaises(ReviewValidationError):
                predict_single_review(bad, pipeline=self.pipeline, stop_words=self.stop_words)

    def test_single_review_predictions_and_edge_cases(self) -> None:
        pos = predict_single_review(
            "An extraordinary masterpiece with brilliant acting and unforgettable cinematography!",
            pipeline=self.pipeline,
            stop_words=self.stop_words,
        )
        self.assertEqual(pos["sentiment"], "Positive")
        self.assertAlmostEqual(pos["positive_probability"] + pos["negative_probability"], 1.0, places=4)
        self.assertGreater(pos["matched_vocabulary_terms"], 0)

        neg = predict_single_review(
            "<b>Terrible</b> boring waste of time! Plot was not good and didn't work.",
            pipeline=self.pipeline,
            stop_words=self.stop_words,
        )
        self.assertEqual(neg["sentiment"], "Negative")
        self.assertAlmostEqual(neg["positive_probability"] + neg["negative_probability"], 1.0, places=4)

        oov = predict_single_review(
            "xyzzy plugh qwertyuiop",
            pipeline=self.pipeline,
            stop_words=self.stop_words,
        )
        self.assertEqual(oov["matched_vocabulary_terms"], 0)
        self.assertIn(oov["sentiment"], ("Positive", "Negative"))

    def test_csv_parsing_encodings_and_errors(self) -> None:
        for bad_bytes in (b"", b"   \n", b"col1,col2\n"):
            with self.assertRaises(ReviewValidationError):
                read_uploaded_csv(bad_bytes)

        latin1_csv = "movie,review\nCafé,Wonderful film and great acting!\n".encode("latin-1")
        df_latin = read_uploaded_csv(latin1_csv)
        self.assertEqual(len(df_latin), 1)
        self.assertEqual(df_latin.loc[0, "movie"], "Café")

    def test_batch_prediction_and_csv_roundtrip(self) -> None:
        csv_bytes = (
            "title,review_text,score\n"
            "Movie 1,Brilliant cinema and phenomenal acting!,9\n"
            "Movie 2,Awful boring waste of time and terrible script.,1\n"
            "Movie 3,,5\n"
            "Movie 4,9999 !!!,5\n"
        ).encode("utf-8")

        raw_df = read_uploaded_csv(csv_bytes)
        res_df, summary = predict_batch_reviews(
            raw_df,
            review_column="review_text",
            pipeline=self.pipeline,
            stop_words=self.stop_words,
        )

        self.assertEqual(summary["total_rows"], 4)
        self.assertEqual(summary["analyzed_rows"], 2)
        self.assertEqual(summary["skipped_rows"], 2)
        self.assertEqual(summary["positive_count"], 1)
        self.assertEqual(summary["negative_count"], 1)
        self.assertEqual(res_df.loc[0, "predicted_sentiment"], "Positive")
        self.assertEqual(res_df.loc[1, "predicted_sentiment"], "Negative")
        self.assertEqual(res_df.loc[2, "predicted_sentiment"], "Invalid / Empty")
        self.assertEqual(res_df.loc[3, "predicted_sentiment"], "Invalid / Empty")

        # Export CSV round-trip
        exported_bytes = res_df.to_csv(index=False).encode("utf-8")
        reloaded = read_uploaded_csv(exported_bytes)
        for col in (
            "cleaned_review",
            "predicted_sentiment",
            "positive_probability",
            "negative_probability",
            "confidence_pct",
        ):
            self.assertIn(col, reloaded.columns)

        with self.assertRaises(ReviewValidationError):
            predict_batch_reviews(raw_df, review_column="score", pipeline=self.pipeline, stop_words=self.stop_words)


if __name__ == "__main__":
    unittest.main()
