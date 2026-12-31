"""
Aplikasi Streamlit Standalone: TextRank · Peringkasan Dokumen Ekstraktif
Jalankan: streamlit run app_textrank.py
"""

import sys
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="TextRank · Peringkasan Ekstraktif",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)

_GABUNGAN_VIEWS = Path(__file__).resolve().parent / "gabungan" / "views"
if str(_GABUNGAN_VIEWS) not in sys.path:
    sys.path.insert(0, str(_GABUNGAN_VIEWS))

from textrank import render_page  # noqa: E402

render_page()
