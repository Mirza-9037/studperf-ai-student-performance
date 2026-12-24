"""Reusable UI pieces."""

import re
from pathlib import Path

import streamlit as st

from app.data import ROOT


def header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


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
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\((?!http)[^)]*\)", r"\1", text)
    st.markdown(text)
