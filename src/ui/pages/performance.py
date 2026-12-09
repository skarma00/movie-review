"""Model Evaluation & Dataset Distribution Dashboard page for CineSense."""

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import EDA_SUMMARY_PATH, MODEL_METRICS_PATH, PROCESSED_DATASET_PATH
from src.ui.components import render_hero_banner, render_kpi_row, render_section_header
from src.ui.data_cache import (
    get_cached_eda_summary,
    get_cached_length_df,
    get_cached_model_metrics,
)
from src.ui.theme import (
    NEGATIVE_RED,
    POSITIVE_GREEN,
    TEXT_MUTED,
    TEXT_PRIMARY,
    WARM_GOLD,
    style_plotly_figure,
)


def build_confusion_matrix_figure(cm: list[list[int]]) -> go.Figure:
    """Build an annotated Plotly heatmap for the 2x2 confusion matrix."""
    labels_x = ["Predicted Negative", "Predicted Positive"]
    labels_y = ["Actual Negative", "Actual Positive"]
    total = sum(sum(row) for row in cm) or 1

    annotations = []
    for r_idx, row in enumerate(cm):
        for c_idx, val in enumerate(row):
            pct = val / total * 100
            annotations.append(
                dict(
                    x=labels_x[c_idx],
                    y=labels_y[r_idx],
                    text=f"<b>{val:,}</b><br>({pct:.2f}%)",
                    showarrow=False,
                    font=dict(color=TEXT_PRIMARY, size=14),
                )
            )

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels_x,
            y=labels_y,
            colorscale=[[0.0, "#161920"], [0.5, "#332226"], [1.0, "#215738"]],
            showscale=True,
            hovertemplate="%{y} | %{x}: %{z:,}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Confusion Matrix (Test Set)",
        annotations=annotations,
        yaxis=dict(autorange="reversed"),
    )
    return style_plotly_figure(fig, height=390)


def build_roc_curve_figure(roc_data: dict[str, list[float]], auc_score: float) -> go.Figure:
    """Build a Plotly ROC curve with diagonal baseline and AUC highlight."""
    fpr = roc_data.get("fpr", [0.0, 1.0])
    tpr = roc_data.get("tpr", [0.0, 1.0])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"Multinomial NB (AUC = {auc_score:.4f})",
            line=dict(color=WARM_GOLD, width=3),
            fill="tozeroy",
            fillcolor="rgba(245, 197, 24, 0.14)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (AUC = 0.50)",
            line=dict(color=TEXT_MUTED, width=1.5, dash="dash"),
        )
    )
    fig.update_layout(
        title=f"ROC Curve (AUC = {auc_score:.4f})",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        legend=dict(x=0.45, y=0.08),
    )
    return style_plotly_figure(fig, height=390)


def build_classification_report_df(report_dict: dict[str, Any]) -> pd.DataFrame:
    """Convert Scikit-learn classification_report dict into a clean DataFrame."""
    rows = []
    for key in ("Negative", "Positive", "macro avg", "weighted avg"):
        if key in report_dict and isinstance(report_dict[key], dict):
            entry = report_dict[key]
            rows.append(
                {
                    "Class / Average": key,
                    "Precision": round(float(entry["precision"]), 4),
                    "Recall": round(float(entry["recall"]), 4),
                    "F1-Score": round(float(entry["f1-score"]), 4),
                    "Support": int(entry["support"]),
                }
            )
    return pd.DataFrame(rows)


def build_top_features_figure(
    items: list[dict[str, Any]],
    title: str,
    color: str,
    use_abs: bool = False,
) -> go.Figure:
    """Build a horizontal bar chart of top predictive Naive Bayes features."""
    df_feat = pd.DataFrame(items).copy()
    if use_abs:
        df_feat["score"] = df_feat["log_odds"].abs()
        x_label = "|Log-Odds Weight|"
    else:
        df_feat["score"] = df_feat["log_odds"]
        x_label = "Log-Odds Weight"

    df_feat = df_feat.iloc[::-1]
    fig = px.bar(
        df_feat,
        x="score",
        y="feature",
        orientation="h",
        title=title,
        labels={"score": x_label, "feature": ""},
    )
    fig.update_traces(marker_color=color)
    return style_plotly_figure(fig, height=430)


def build_split_distribution_figure(split_info: dict[str, Any]) -> go.Figure:
    """Build a grouped bar chart of stratified Train vs. Test class counts."""
    train_dist = split_info.get("train_class_distribution", {})
    test_dist = split_info.get("test_class_distribution", {})

    fig = go.Figure(
        data=[
            go.Bar(
                name="Positive",
                x=["Training Set (80%)", "Test Set (20%)"],
                y=[train_dist.get("positive", 0), test_dist.get("positive", 0)],
                marker_color=POSITIVE_GREEN,
                text=[f"{train_dist.get('positive', 0):,}", f"{test_dist.get('positive', 0):,}"],
                textposition="auto",
            ),
            go.Bar(
                name="Negative",
                x=["Training Set (80%)", "Test Set (20%)"],
                y=[train_dist.get("negative", 0), test_dist.get("negative", 0)],
                marker_color=NEGATIVE_RED,
                text=[f"{train_dist.get('negative', 0):,}", f"{test_dist.get('negative', 0):,}"],
                textposition="auto",
            ),
        ]
    )
    fig.update_layout(title="Stratified Train vs. Test Class Split", barmode="group")
    return style_plotly_figure(fig, height=360)


def build_dataset_balance_figure(sentiment_dist: dict[str, dict[str, Any]]) -> go.Figure:
    """Build a donut chart of overall cleaned IMDB dataset balance."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Positive", "Negative"],
                values=[
                    sentiment_dist.get("positive", {}).get("count", 0),
                    sentiment_dist.get("negative", {}).get("count", 0),
                ],
                hole=0.55,
                marker=dict(colors=[POSITIVE_GREEN, NEGATIVE_RED], line=dict(color="#0B0D12", width=2)),
                textinfo="label+percent+value",
                textfont=dict(color=TEXT_PRIMARY, size=13),
            )
        ]
    )
    fig.update_layout(title="Cleaned IMDB Dataset Sentiment Balance")
    return style_plotly_figure(fig, height=360)


def build_word_length_histogram(df: pd.DataFrame) -> go.Figure:
    """Build an overlapping histogram of cleaned review word counts by sentiment."""
    plot_df = df[df["clean_word_count"] <= 500].copy()
    plot_df["Sentiment"] = plot_df["sentiment"].str.capitalize()
    fig = px.histogram(
        plot_df,
        x="clean_word_count",
        color="Sentiment",
        barmode="overlay",
        nbins=50,
        opacity=0.68,
        color_discrete_map={"Positive": POSITIVE_GREEN, "Negative": NEGATIVE_RED},
        title="Cleaned Review Length Distribution (up to 500 words)",
        labels={"clean_word_count": "Cleaned Word Count", "count": "Reviews"},
    )
    return style_plotly_figure(fig, height=370)


def render_performance_page() -> None:
    """Render the full Model Evaluation Dashboard."""
    render_hero_banner(
        eyebrow="MODEL EVALUATION DASHBOARD",
        title="Performance, Diagnostics & Dataset Insights",
        subtitle=(
            "Complete test-set evaluation of the Multinomial Naive Bayes model on 9,917 unseen "
            "stratified IMDB reviews, alongside dataset distribution analytics."
        ),
        badge_text="Actual Test Metrics • Zero Hardcoded Values",
    )

    if not MODEL_METRICS_PATH.is_file():
        st.error("Model metrics file not found. Run `python -m src.model` first.")
        return

    metrics = get_cached_model_metrics()
    split_info = metrics.get("dataset_split", {})

    render_kpi_row(
        [
            {
                "label": "Accuracy",
                "value": f"{metrics['accuracy'] * 100:.2f}%",
                "note": f"{split_info.get('test_samples', 0):,} test reviews",
                "accent": "green",
            },
            {
                "label": "Precision",
                "value": f"{metrics['precision'] * 100:.2f}%",
                "note": "Positive class precision",
                "accent": "gold",
            },
            {
                "label": "Recall",
                "value": f"{metrics['recall'] * 100:.2f}%",
                "note": "Positive class recall",
                "accent": "gold",
            },
            {
                "label": "F1-Score",
                "value": f"{metrics['f1_score'] * 100:.2f}%",
                "note": "Balanced precision/recall",
                "accent": "green",
            },
            {
                "label": "ROC-AUC",
                "value": f"{metrics['roc_auc']:.4f}",
                "note": "Class separation score",
                "accent": "red",
            },
        ]
    )

    render_section_header(
        "Confusion Matrix & ROC-AUC Curve",
        "Inspect classification errors (False Positives / False Negatives) and threshold performance.",
    )
    c_cm, c_roc = st.columns(2)
    with c_cm:
        st.plotly_chart(
            build_confusion_matrix_figure(metrics["confusion_matrix"]),
            width="stretch",
        )
    with c_roc:
        st.plotly_chart(
            build_roc_curve_figure(metrics["roc_curve"], metrics["roc_auc"]),
            width="stretch",
        )

    render_section_header(
        "Classification Report",
        "Per-class precision, recall, F1-score, and support on the held-out test set.",
    )
    report_df = build_classification_report_df(metrics["classification_report"])
    st.dataframe(report_df, width="stretch", hide_index=True)

    with st.expander("View Raw Scikit-learn Text Classification Report"):
        st.code(metrics.get("classification_report_text", ""), language=None)

    top_features = metrics.get("top_features", {})
    if top_features:
        render_section_header(
            "Top Predictive N-Grams Learned by Naive Bayes",
            "Words and two-word phrases with the strongest positive vs. negative log-odds.",
        )
        f_pos, f_neg = st.columns(2)
        with f_pos:
            st.plotly_chart(
                build_top_features_figure(
                    top_features.get("positive", []),
                    "Top 15 Positive Indicators",
                    POSITIVE_GREEN,
                ),
                width="stretch",
            )
        with f_neg:
            st.plotly_chart(
                build_top_features_figure(
                    top_features.get("negative", []),
                    "Top 15 Negative Indicators (Magnitude)",
                    NEGATIVE_RED,
                    use_abs=True,
                ),
                width="stretch",
            )

    if EDA_SUMMARY_PATH.is_file() and PROCESSED_DATASET_PATH.is_file():
        eda = get_cached_eda_summary()
        clean_df = get_cached_length_df()

        render_section_header(
            "Dataset & Stratified Split Distributions",
            "Actual class balance, 80/20 stratified split counts, and cleaned review length distributions.",
        )
        d1, d2 = st.columns(2)
        with d1:
            st.plotly_chart(
                build_dataset_balance_figure(eda.get("sentiment_distribution", {})),
                width="stretch",
            )
        with d2:
            st.plotly_chart(
                build_split_distribution_figure(split_info),
                width="stretch",
            )

        st.plotly_chart(build_word_length_histogram(clean_df), width="stretch")
    else:
        st.info("EDA summary or cleaned dataset CSV not found. Run Phase 2 scripts to display dataset charts.")
