# =============================================================================
# PPW Studio (Gabungan) — Top Navbar: Ko-sitasi Jurnal & PageRank (WebRank)
# Klik item pada navbar atas -> sidebar & konten otomatis berganti sesuai aplikasi.
# =============================================================================
import streamlit as st

st.set_page_config(
    page_title="PPW Studio · Ko-sitasi & PageRank",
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
    ],
    position="top",
)
pg.run()
