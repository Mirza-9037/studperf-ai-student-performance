"""Shared presentation components for the StudPerf interface."""
import re
from pathlib import Path
import streamlit as st
from app.data import ROOT


def header(title: str, subtitle: str, eyebrow: str = "STUDPERF INTELLIGENCE") -> None:
    st.markdown(f'<div class="small-eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="lead-copy">{subtitle}</p>', unsafe_allow_html=True)
    st.markdown("<hr>", unsafe_allow_html=True)


def show_image(path: Path, caption: str | None = None) -> None:
    if not path.exists():
        st.warning(f"Image missing: {path.relative_to(ROOT).as_posix()}")
        return
    try:
        st.image(str(path), caption=caption, width="stretch")
    except Exception as error:
        st.warning(f"Could not show {path.name}: {error}")


def show_report(path: Path) -> None:
    """Render Markdown while stripping broken local links and images."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        st.warning(f"Report missing: {path.relative_to(ROOT).as_posix()}")
        return
    except Exception as error:
        st.warning(f"Could not read {path.name}: {error}")
        return
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\((?!http)[^)]*\)", r"\1", text)
    st.markdown(text)
