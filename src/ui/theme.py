"""Simple, clean dark theme and Plotly styling for CineSense."""

import plotly.graph_objects as go
import streamlit as st

BG_MIDNIGHT = "#0E1015"
BG_CHARCOAL = "#161920"
BG_ELEVATED = "#1C2029"
BORDER_SUBTLE = "#262B36"
CINEMATIC_RED = "#DC2626"
WARM_GOLD = "#D4A74A"
POSITIVE_GREEN = "#22C55E"
NEGATIVE_RED = "#DC2626"
TEXT_PRIMARY = "#F1F3F5"
TEXT_MUTED = "#9CA3AF"


def inject_cinematic_theme() -> None:
    """Inject clean, restrained dark CSS without heavy gradients or decorative clutter."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {BG_MIDNIGHT};
            color: {TEXT_PRIMARY};
        }}

        footer {{ visibility: hidden; }}
        header[data-testid="stHeader"] {{
            background-color: {BG_MIDNIGHT};
            border-bottom: 1px solid {BORDER_SUBTLE};
        }}

        section[data-testid="stSidebar"] {{
            background-color: #0B0D11;
            border-right: 1px solid {BORDER_SUBTLE};
        }}

        /* Clean sidebar navigation */
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 0.25rem;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {{
            display: none !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            background: transparent;
            border: 1px solid transparent;
            border-radius: 6px;
            padding: 0.5rem 0.75rem;
            width: 100%;
            color: {TEXT_MUTED};
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background-color: {BG_CHARCOAL};
            color: {TEXT_PRIMARY};
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
            background-color: {BG_ELEVATED};
            border-color: {BORDER_SUBTLE};
            border-left: 3px solid {CINEMATIC_RED};
            color: {TEXT_PRIMARY};
            font-weight: 600;
        }}

        /* Simple flat page header */
        .cs-hero {{
            background-color: {BG_CHARCOAL};
            border: 1px solid {BORDER_SUBTLE};
            border-left: 3px solid {CINEMATIC_RED};
            border-radius: 8px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
        }}
        .cs-eyebrow {{
            color: {WARM_GOLD};
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.3rem;
        }}
        .cs-hero-title {{
            color: {TEXT_PRIMARY};
            font-size: 1.65rem;
            font-weight: 700;
            line-height: 1.25;
            margin: 0 0 0.35rem 0;
        }}
        .cs-hero-subtitle {{
            color: {TEXT_MUTED};
            font-size: 0.94rem;
            line-height: 1.5;
            margin: 0;
            max-width: 75ch;
        }}
        .cs-badge {{
            margin-top: 0.65rem;
            font-size: 0.78rem;
            color: {TEXT_MUTED};
        }}

        /* Simple KPI boxes */
        .cs-kpi-card {{
            background-color: {BG_CHARCOAL};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 8px;
            padding: 0.95rem 1.1rem;
            height: 100%;
        }}
        .cs-kpi-accent-red {{ border-top: 2px solid {CINEMATIC_RED}; }}
        .cs-kpi-accent-gold {{ border-top: 2px solid {WARM_GOLD}; }}
        .cs-kpi-accent-green {{ border-top: 2px solid {POSITIVE_GREEN}; }}
        .cs-kpi-label {{
            color: {TEXT_MUTED};
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }}
        .cs-kpi-value {{
            color: {TEXT_PRIMARY};
            font-size: 1.55rem;
            font-weight: 700;
            line-height: 1.2;
        }}
        .cs-kpi-note {{
            color: {TEXT_MUTED};
            font-size: 0.78rem;
            margin-top: 0.25rem;
        }}

        /* Simple flat content card */
        .cs-card {{
            background-color: {BG_CHARCOAL};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 8px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.85rem;
            height: 100%;
        }}
        .cs-card-title {{
            color: {TEXT_PRIMARY};
            font-size: 0.98rem;
            font-weight: 600;
            margin-bottom: 0.3rem;
        }}
        .cs-card-body {{
            color: {TEXT_MUTED};
            font-size: 0.88rem;
            line-height: 1.5;
        }}

        /* Section headers */
        .cs-section-title {{
            color: {TEXT_PRIMARY};
            font-size: 1.12rem;
            font-weight: 600;
            margin: 1.1rem 0 0.2rem 0;
        }}
        .cs-section-sub {{
            color: {TEXT_MUTED};
            font-size: 0.86rem;
            margin-bottom: 0.75rem;
        }}

        /* Flat clean buttons */
        .stButton > button, .stDownloadButton > button {{
            background-color: {BG_ELEVATED};
            color: {TEXT_PRIMARY};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 6px;
            padding: 0.48rem 0.95rem;
            font-weight: 500;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            background-color: #232834;
            border-color: #383F50;
            color: {TEXT_PRIMARY};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_figure(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply clean dark styling to Plotly figures."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=BG_CHARCOAL,
        font=dict(color=TEXT_PRIMARY, size=12),
        margin=dict(l=20, r=20, t=44, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_PRIMARY)),
    )
    fig.update_xaxes(gridcolor=BORDER_SUBTLE, zerolinecolor=BORDER_SUBTLE)
    fig.update_yaxes(gridcolor=BORDER_SUBTLE, zerolinecolor=BORDER_SUBTLE)
    return fig
