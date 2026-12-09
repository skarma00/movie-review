"""Simple, reusable UI components for CineSense."""

import html
from typing import Sequence

import streamlit as st

from src.config import APP_NAME, APP_TITLE, APP_VERSION


def render_sidebar_brand() -> None:
    """Render a clean text brand header inside the sidebar."""
    st.sidebar.markdown(
        f"""
        <div style="padding: 0.3rem 0 0.75rem 0; border-bottom: 1px solid #262B36; margin-bottom: 0.75rem;">
            <div style="font-size: 1.25rem; font-weight: 700; color: #F1F3F5;">
                Cine<span style="color: #DC2626;">Sense</span>
            </div>
            <div style="font-size: 0.76rem; color: #9CA3AF; margin-top: 0.15rem;">
                Movie Sentiment Analysis &bull; v{html.escape(APP_VERSION)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_footer() -> None:
    """Render project metadata at the bottom of the sidebar."""
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"""
        <div style="font-size: 0.76rem; color: #9CA3AF; line-height: 1.5;">
            <strong style="color: #F1F3F5;">{html.escape(APP_NAME)}</strong><br/>
            {html.escape(APP_TITLE)}<br/>
            TF-IDF + Multinomial Naive Bayes
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero_banner(
    eyebrow: str,
    title: str,
    subtitle: str,
    badge_text: str | None = None,
) -> None:
    """Render a clean, flat page header block."""
    badge_html = (
        f'<div class="cs-badge">{html.escape(badge_text)}</div>' if badge_text else ""
    )
    st.markdown(
        f"""
        <div class="cs-hero">
            <div class="cs-eyebrow">{html.escape(eyebrow)}</div>
            <h1 class="cs-hero-title">{html.escape(title)}</h1>
            <p class="cs-hero-subtitle">{html.escape(subtitle)}</p>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str | None = None) -> None:
    """Render a styled section title with an optional subtitle."""
    sub_html = f'<div class="cs-section-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="cs-section-title">{html.escape(title)}</div>
        {sub_html}
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(items: Sequence[dict[str, str]]) -> None:
    """Render a responsive row of clean metric cards."""
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        accent = item.get("accent", "gold")
        accent_cls = f"cs-kpi-accent-{accent}"
        note = item.get("note", "")
        note_html = f'<div class="cs-kpi-note">{html.escape(note)}</div>' if note else ""
        with col:
            st.markdown(
                f"""
                <div class="cs-kpi-card {accent_cls}">
                    <div class="cs-kpi-label">{html.escape(item['label'])}</div>
                    <div class="cs-kpi-value">{html.escape(item['value'])}</div>
                    {note_html}
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_info_card(title: str, body: str, icon: str = "") -> None:
    """Render a simple flat informational card without emoji clutter."""
    st.markdown(
        f"""
        <div class="cs-card">
            <div class="cs-card-title">{html.escape(title)}</div>
            <div class="cs-card-body">{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
