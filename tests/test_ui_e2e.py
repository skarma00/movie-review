"""End-to-end Streamlit AppTest suite covering every page, button, and scenario."""

import unittest

from streamlit.testing.v1 import AppTest

import app
from src.predictor import predict_batch_reviews
from src.ui.pages.batch_review import (
    SAMPLE_BATCH_DF,
    _build_batch_donut,
    _build_confidence_histogram,
    _guess_review_column,
)


class TestCineSenseUI(unittest.TestCase):
    """Exercise all 5 pages, navigation buttons, and interactive inputs via AppTest."""

    def test_all_pages_and_home_quick_navigation(self) -> None:
        at = AppTest.from_file("app.py").run(timeout=25)
        self.assertFalse(at.exception)

        nav_checks = [
            ("home_nav_single", "Single Movie Review Analysis"),
            ("home_nav_batch", "Batch Movie Review Analysis"),
            ("home_nav_perf", "MODEL EVALUATION DASHBOARD"),
            ("home_nav_about", "How CineSense Works Under the Hood"),
        ]
        for btn_key, expected_heading in nav_checks:
            at.sidebar.radio[0].set_value(app.PAGE_NAMES["home"]).run(timeout=20)
            self.assertFalse(at.exception)
            btn = [b for b in at.button if b.key == btn_key][0]
            btn.click().run(timeout=25)
            self.assertFalse(at.exception)
            rendered = " ".join(m.value for m in at.markdown)
            self.assertIn(expected_heading, rendered)

    def test_single_review_buttons_and_input_scenarios(self) -> None:
        at = AppTest.from_file("app.py").run(timeout=20)
        at.sidebar.radio[0].set_value(app.PAGE_NAMES["single"]).run(timeout=20)
        self.assertFalse(at.exception)

        # 1. Empty submission -> validation warning
        [b for b in at.button if b.key == "analyze_single_btn"][0].click().run(timeout=15)
        self.assertFalse(at.exception)
        self.assertEqual(len(at.warning), 1)

        # 2. Symbol-only submission -> validation warning
        at.text_area[0].set_value("12345 !!! ???").run(timeout=15)
        [b for b in at.button if b.key == "analyze_single_btn"][0].click().run(timeout=15)
        self.assertEqual(len(at.warning), 1)

        # 3. Positive sample preset -> Positive verdict
        [b for b in at.button if b.key == "sample_pos_btn"][0].click().run(timeout=15)
        [b for b in at.button if b.key == "analyze_single_btn"][0].click().run(timeout=15)
        self.assertTrue(any("POSITIVE SENTIMENT" in m.value for m in at.markdown))

        # 4. Negative sample preset -> Negative verdict
        [b for b in at.button if b.key == "sample_neg_btn"][0].click().run(timeout=15)
        [b for b in at.button if b.key == "analyze_single_btn"][0].click().run(timeout=15)
        self.assertTrue(any("NEGATIVE SENTIMENT" in m.value for m in at.markdown))

        # 5. Negation sample preset -> Negative verdict
        [b for b in at.button if b.key == "sample_negation_btn"][0].click().run(timeout=15)
        [b for b in at.button if b.key == "analyze_single_btn"][0].click().run(timeout=15)
        self.assertTrue(any("NEGATIVE SENTIMENT" in m.value for m in at.markdown))

        # 6. Out-of-vocabulary input -> gentle OOV warning
        at.text_area[0].set_value("xyzzy plugh qwertyuiop").run(timeout=15)
        [b for b in at.button if b.key == "analyze_single_btn"][0].click().run(timeout=15)
        self.assertTrue(any("trained IMDB vocabulary" in w.value for w in at.warning))

        # 7. Clear button -> empties text area
        [b for b in at.button if b.key == "clear_review_btn"][0].click().run(timeout=15)
        self.assertEqual(at.text_area[0].value, "")

    def test_batch_page_and_charts(self) -> None:
        at = AppTest.from_file("app.py").run(timeout=20)
        at.sidebar.radio[0].set_value(app.PAGE_NAMES["batch"]).run(timeout=20)
        self.assertFalse(at.exception)
        self.assertEqual(len(at.info), 1)

        # Verify sample CSV column detection, scoring, and Plotly charts
        self.assertEqual(_guess_review_column(SAMPLE_BATCH_DF), 1)
        res_df, summary = predict_batch_reviews(SAMPLE_BATCH_DF, review_column="review")
        self.assertEqual(summary["analyzed_rows"], 6)
        self.assertEqual(len(_build_batch_donut(summary).data), 1)
        self.assertGreaterEqual(len(_build_confidence_histogram(res_df).data), 1)

        # Verify download button exists on batch page
        self.assertGreaterEqual(len(at.get("download_button")), 1)

    def test_performance_and_about_pages(self) -> None:
        at = AppTest.from_file("app.py").run(timeout=20)
        at.sidebar.radio[0].set_value(app.PAGE_NAMES["performance"]).run(timeout=25)
        self.assertFalse(at.exception)
        self.assertEqual(len(at.dataframe), 1)

        at.sidebar.radio[0].set_value(app.PAGE_NAMES["about"]).run(timeout=20)
        self.assertFalse(at.exception)
        self.assertEqual(len(at.dataframe), 1)


if __name__ == "__main__":
    unittest.main()
