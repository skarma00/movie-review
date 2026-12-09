"""Batch review analysis page with CSV upload, prediction charts, and CSV export."""

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import MODEL_PIPELINE_PATH
from src.predictor import ReviewValidationError, predict_batch_reviews, read_uploaded_csv
from src.ui.components import render_hero_banner, render_kpi_row, render_section_header
from src.ui.data_cache import get_cached_pipeline, get_cached_stopwords
from src.ui.theme import NEGATIVE_RED, POSITIVE_GREEN, TEXT_PRIMARY, style_plotly_figure

SAMPLE_BATCH_DF = pd.DataFrame(
    [
        {"movie_title": "Inception", "review": "Mind-bending concept, brilliant visuals, and an unforgettable score."},
        {"movie_title": "The Room", "review": "Terrible acting, nonsensical dialogue, and a complete waste of time."},
        {"movie_title": "Interstellar", "review": "Emotionally powerful and visually awe-inspiring cinema."},
        {"movie_title": "Sequel X", "review": "The trailer looked good, but the plot was not good and dragged endlessly."},
        {"movie_title": "Parasite", "review": "Sharp, gripping, and brilliantly directed from start to finish."},
        {"movie_title": "Action Flop", "review": "Boring clichés, awful pacing, and zero character development."},
    ]
)


def _guess_review_column(df: pd.DataFrame) -> int:
    """Pick the most likely review text column index as the default selection."""
    preferred_names = ("review", "reviews", "text", "comment", "feedback", "content")
    lower_cols = [col.lower().strip() for col in df.columns]
    for target in preferred_names:
        if target in lower_cols:
            return lower_cols.index(target)
    for idx, col in enumerate(df.columns):
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            return idx
    return 0


def _build_batch_donut(summary: dict[str, Any]) -> go.Figure:
    """Build a donut chart showing Positive vs Negative batch counts."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Positive", "Negative"],
                values=[summary["positive_count"], summary["negative_count"]],
                hole=0.55,
                marker=dict(
                    colors=[POSITIVE_GREEN, NEGATIVE_RED],
                    line=dict(color="#0B0D12", width=2),
                ),
                textinfo="label+percent+value",
                textfont=dict(color=TEXT_PRIMARY, size=13),
            )
        ]
    )
    fig.update_layout(title="Predicted Sentiment Breakdown")
    return style_plotly_figure(fig, height=340)


def _build_confidence_histogram(result_df: pd.DataFrame) -> go.Figure:
    """Build a histogram of prediction confidence scores split by sentiment."""
    valid_df = result_df[result_df["predicted_sentiment"].isin(["Positive", "Negative"])].copy()
    fig = px.histogram(
        valid_df,
        x="confidence_pct",
        color="predicted_sentiment",
        barmode="overlay",
        nbins=20,
        opacity=0.72,
        color_discrete_map={"Positive": POSITIVE_GREEN, "Negative": NEGATIVE_RED},
        title="Prediction Confidence Distribution (%)",
        labels={"confidence_pct": "Confidence (%)", "predicted_sentiment": "Sentiment"},
    )
    fig.update_xaxes(range=[48, 102])
    return style_plotly_figure(fig, height=340)


def render_batch_review_page() -> None:
    """Render the interactive Batch Review Analysis page."""
    render_hero_banner(
        eyebrow="BATCH SCORING WORKSPACE",
        title="Batch Movie Review Analysis",
        subtitle=(
            "Upload a CSV file of movie reviews, choose the review text column, classify all rows "
            "at once using Multinomial Naive Bayes, explore summary charts, and download the analyzed CSV."
        ),
        badge_text="Live CSV Batch Scoring • Export Ready",
    )

    if not MODEL_PIPELINE_PATH.is_file():
        st.error(
            "Trained model pipeline not found at `models/cinesense_nb_pipeline.joblib`. "
            "Run `python -m src.model` first."
        )
        return

    render_section_header(
        "1. Upload CSV File",
        "Upload any CSV containing movie reviews, or download our sample template to test immediately.",
    )
    up_col, sample_col = st.columns([2, 1])
    with up_col:
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=["csv"],
            key="batch_csv_uploader",
        )
    with sample_col:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        st.download_button(
            label="Download Sample CSV",
            data=SAMPLE_BATCH_DF.to_csv(index=False).encode("utf-8"),
            file_name="cinesense_sample_reviews.csv",
            mime="text/csv",
            key="download_sample_csv_btn",
            width="stretch",
        )

    if uploaded_file is None:
        st.info("Upload a `.csv` file above to preview columns and run batch sentiment scoring.")
        return

    try:
        uploaded_df = read_uploaded_csv(uploaded_file.getvalue())
    except ReviewValidationError as exc:
        st.warning(str(exc))
        return
    except Exception as exc:
        st.error(f"Failed to read uploaded CSV: {exc}")
        return

    st.caption(
        f"Loaded **{uploaded_file.name}** — {len(uploaded_df):,} rows × {len(uploaded_df.columns)} columns"
    )
    with st.expander("Preview Uploaded CSV (First 5 Rows)", expanded=True):
        st.dataframe(uploaded_df.head(5), width="stretch", hide_index=True)

    render_section_header(
        "2. Select Review Column & Run Analysis",
        "Pick the column containing the movie review text.",
    )
    c_sel, c_btn = st.columns([2, 1])
    with c_sel:
        selected_col = st.selectbox(
            "Review Text Column",
            options=list(uploaded_df.columns),
            index=_guess_review_column(uploaded_df),
            key="batch_review_col_select",
        )
    with c_btn:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        run_clicked = st.button("Run Batch Analysis", key="run_batch_btn", width="stretch")

    file_signature = f"{uploaded_file.name}:{uploaded_file.size}:{selected_col}"
    if run_clicked:
        try:
            pipeline = get_cached_pipeline()
            stop_words = get_cached_stopwords()
            with st.spinner("Analyzing batch reviews..."):
                result_df, summary = predict_batch_reviews(
                    uploaded_df,
                    review_column=selected_col,
                    pipeline=pipeline,
                    stop_words=stop_words,
                )
            st.session_state["batch_result_signature"] = file_signature
            st.session_state["batch_result_df"] = result_df
            st.session_state["batch_result_summary"] = summary
        except ReviewValidationError as exc:
            st.warning(str(exc))
            return
        except Exception as exc:
            st.error(f"An error occurred during batch prediction: {exc}")
            return

    if st.session_state.get("batch_result_signature") != file_signature:
        return

    result_df: pd.DataFrame = st.session_state["batch_result_df"]
    summary: dict[str, Any] = st.session_state["batch_result_summary"]

    render_section_header(
        "3. Batch Analysis Results",
        "Real predictions generated by the saved TF-IDF + Multinomial Naive Bayes pipeline.",
    )
    render_kpi_row(
        [
            {
                "label": "Total Rows",
                "value": f"{summary['total_rows']:,}",
                "note": f"Analyzed: {summary['analyzed_rows']:,}",
                "accent": "gold",
            },
            {
                "label": "Positive Reviews",
                "value": f"{summary['positive_count']:,}",
                "note": f"{summary['positive_pct']:.1f}% of analyzed",
                "accent": "green",
            },
            {
                "label": "Negative Reviews",
                "value": f"{summary['negative_count']:,}",
                "note": f"{summary['negative_pct']:.1f}% of analyzed",
                "accent": "red",
            },
            {
                "label": "Avg. Confidence",
                "value": f"{summary['avg_confidence_pct']:.2f}%",
                "note": f"Skipped/empty: {summary['skipped_rows']:,}",
                "accent": "gold",
            },
        ]
    )

    if summary["skipped_rows"] > 0:
        st.warning(
            f"{summary['skipped_rows']} row(s) had missing or non-analyzable text in "
            f"'{selected_col}' and were marked as 'Invalid / Empty'."
        )

    ch1, ch2 = st.columns(2)
    with ch1:
        st.plotly_chart(_build_batch_donut(summary), width="stretch")
    with ch2:
        st.plotly_chart(_build_confidence_histogram(result_df), width="stretch")

    filter_options = ["All", "Positive", "Negative"]
    if summary["skipped_rows"] > 0:
        filter_options.append("Invalid / Empty")

    sentiment_filter = st.selectbox(
        "Filter Analyzed Rows by Sentiment",
        options=filter_options,
        index=0,
        key="batch_filter_select",
    )
    display_df = (
        result_df
        if sentiment_filter == "All"
        else result_df[result_df["predicted_sentiment"] == sentiment_filter]
    )
    st.dataframe(display_df, width="stretch", hide_index=True)

    export_bytes = result_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Analyzed CSV",
        data=export_bytes,
        file_name="cinesense_analyzed_reviews.csv",
        mime="text/csv",
        key="download_batch_results_btn",
    )
