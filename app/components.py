"""Reusable visual components for the StudPerf interface."""

import re
from pathlib import Path

import streamlit as st

from app.data import ROOT


def apply_theme() -> None:
    st.markdown("""
    <style>
    :root { --sp-red:#c62828; --sp-ink:#171717; --sp-muted:#777; --sp-line:#e7e7e7; --sp-paper:#fff; }
    .stApp { background: #f7f7f7; color: var(--sp-ink); }
    [data-testid="stSidebar"] { background: #171717; border-right: 1px solid #292929; }
    [data-testid="stSidebar"] * { color: #f5f5f5 !important; }
    [data-testid="stSidebar"] [aria-current="page"] { background: #c62828 !important; border-radius: 9px; }
    .block-container { max-width: 1440px; padding-top: 2.2rem; padding-bottom: 3rem; }
    h1, h2, h3 { color: #171717; letter-spacing: -0.035em; }
    h1 { font-size: clamp(2rem, 4vw, 3.1rem) !important; font-weight: 750 !important; }
    h2 { font-size: 1.45rem !important; font-weight: 700 !important; }
    [data-testid="stMetric"] { background: #fff; border: 1px solid var(--sp-line); border-radius: 14px; padding: 18px 20px; box-shadow: 0 3px 14px rgba(0,0,0,.025); }
    [data-testid="stMetricLabel"] { color: #777 !important; font-size: .78rem !important; text-transform: uppercase; letter-spacing: .08em; }
    [data-testid="stMetricValue"] { color: #171717 !important; font-weight: 750; }
    div[data-testid="stForm"] { background: #fff; border: 1px solid var(--sp-line); border-radius: 16px; padding: 22px; }
    div.stButton > button, div.stFormSubmitButton > button { border-radius: 9px; border: 0; background: #c62828; color: white; font-weight: 650; padding: .6rem 1.2rem; }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover { background: #a91f1f; color: white; }
    [data-testid="stExpander"] { background: #fff; border: 1px solid var(--sp-line); border-radius: 12px; }
    [data-testid="stTabs"] button[aria-selected="true"] { color: #c62828 !important; border-bottom-color: #c62828 !important; }
    [data-testid="stDataFrame"] { border: 1px solid var(--sp-line); border-radius: 12px; overflow: hidden; }
    .sp-kicker { color:#c62828; font-size:.72rem; font-weight:800; letter-spacing:.16em; text-transform:uppercase; margin-bottom:.55rem; }
    .sp-subtitle { color:#777; font-size:1rem; margin-top:-.65rem; margin-bottom:1.8rem; }
    .sp-rule { height:3px; width:54px; background:#c62828; border-radius:5px; margin:.8rem 0 1.3rem; }
    </style>
    """, unsafe_allow_html=True)


def header(title: str, subtitle: str) -> None:
    apply_theme()
    st.markdown(f'<div class="sp-kicker">STUDPREF / STUDENT INTELLIGENCE</div><h1>{title}</h1><div class="sp-rule"></div><p class="sp-subtitle">{subtitle}</p>', unsafe_allow_html=True)


def show_image(path: Path, caption: str | None = None) -> None:
    if not path.exists():
        st.warning(f"Image missing: {path.relative_to(ROOT).as_posix()}")
        return
    try:
        st.image(str(path), caption=caption, width="stretch")
    except Exception as error:
        st.warning(f"Could not show {path.name}: {error}")


def show_report(path: Path) -> None:
    """Render a Markdown report. Local links and images are removed because they do not resolve in the app."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        st.warning(f"Report missing: {path.relative_to(ROOT).as_posix()}")
        return
    except Exception as error:
        st.warning(f"Could not read {path.name}: {error}")
        return
    text = re.sub(r"![[^]]*]([^)]*)", "", text)
    text = re.sub(r"[([^]]+)]((?!http)[^)]*)", r"\1", text)
    st.markdown(text)
