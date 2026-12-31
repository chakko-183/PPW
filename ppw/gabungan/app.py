# =============================================================================
# PPW Studio (Gabungan) — Top Navbar: Ko-sitasi, PageRank, TextRank, PageRank Kalimat
# Klik item pada navbar atas -> sidebar & konten otomatis berganti sesuai aplikasi.
# =============================================================================
import streamlit as st

st.set_page_config(
    page_title="PPW Studio · Ko-sitasi, PageRank & TextRank",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)

pg = st.navigation(
    [
        st.Page(
            "views/kositasi_jurnal.py",
            title="Ko-sitasi Jurnal",
            icon="📚",
            url_path="kositasi",
            default=True,
        ),
        st.Page(
            "views/pagerank.py",
            title="PageRank (WebRank)",
            icon="🕸️",
            url_path="pagerank",
        ),
        st.Page(
            "views/textrank.py",
            title="TextRank (Ringkasan)",
            icon="📝",
            url_path="textrank",
        ),
        st.Page(
            "views/pagerank_kalimat.py",
            title="PageRank Kalimat",
            icon="🔗",
            url_path="pagerank-kalimat",
        ),
    ],
    position="top",
)
pg.run()
