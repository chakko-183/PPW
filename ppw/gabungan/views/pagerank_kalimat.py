"""
Halaman Streamlit: PageRank Kalimat (Crawling Dokumen -> TF-IDF -> Cosine Similarity -> Graph -> PageRank).
Pasangan untuk notebook pagerank_kalimat.ipynb.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

try:
    import plotly.graph_objects as go
except ImportError:
    go = None

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import textrank_engine as te  # noqa: E402

try:
    _VER = tuple(int(x) for x in st.__version__.split(".")[:2])
except ValueError:
    _VER = (1, 0)
WIDE = {"width": "stretch"} if _VER >= (1, 50) else {"use_container_width": True}


def render_page():
    st.markdown(
        """
<style>
#MainMenu, footer {visibility: hidden;}
.hero-pk {
    padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.1rem;
    background: linear-gradient(135deg, #3b0764 0%, #7c3aed 55%, #db2777 100%);
    color: #f8fafc; box-shadow: 0 10px 28px rgba(124, 58, 237, .28);
}
.hero-pk h1 {margin: 0; font-size: 2rem; font-weight: 800;}
.hero-pk p {margin: .35rem 0 0; opacity: .92; font-size: .98rem;}
.summary-pk {
    background: rgba(15, 23, 42, 0.72); border: 1px solid #c084fc; border-radius: 14px;
    padding: 1.1rem 1.3rem; line-height: 1.7; font-size: 1.02rem;
}
</style>
<div class="hero-pk">
  <h1>🔗 PageRank Kalimat (Crawling · TF-IDF · Cosine Graph)</h1>
  <p>Ekstrak kalimat dari dokumen hasil crawling URL, bentuk vektor TF-IDF, hitung matriks <b>Cosine Similarity</b>,
  batasi sisi graf dengan threshold tertentu, lalu hitung <b>PageRank</b> untuk melihat kalimat paling sentral.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("⚙️ Parameter PageRank Kalimat")
        mode = st.radio("Sumber Dokumen", ["URL Artikel Web", "Teks Dokumen"], index=0, key="pk_mode")
        threshold = st.slider("Batas sisi graf (Cosine >= threshold)", 0.00, 0.50, 0.10, 0.02, key="pk_thr")
        damping = st.slider("Damping factor (d)", 0.50, 0.95, 0.85, 0.05, key="pk_damp")
        top_k = st.slider("Top kalimat ringkasan", 1, 8, 3, 1, key="pk_topk")

    judul = "Andrea Dian Sembuh dari Corona, Ini Artinya"
    teks = te.CONTOH_DOKUMEN_PAGERANK

    if mode == "URL Artikel Web":
        url_in = st.text_input(
            "URL Artikel (default sesuai notebook pagerank_kalimat.ipynb)",
            value="https://health.detik.com/berita-detikhealth/d-4965904/andrea-dian-sembuh-dari-corona-ini-artinya",
            key="pk_url",
        )
        if st.button("🌐 Crawl & Hitung PageRank Kalimat", type="primary", key="pk_btn"):
            with st.spinner("Mengambil artikel & mengekstrak kalimat..."):
                try:
                    t_out, pars = te.ambil_artikel_url(url_in)
                    st.session_state["pk_title"] = t_out
                    st.session_state["pk_text"] = " ".join(pars)
                except Exception as e:
                    st.error(f"Gagal mengambil URL: {e}")
        judul = st.session_state.get("pk_title", judul)
        teks = st.session_state.get("pk_text", teks)
    else:
        judul = st.text_input("Judul Dokumen", value=judul, key="pk_manual_title")
        teks = st.text_area("Isi Dokumen", value=teks, height=190, key="pk_manual_text")

    sentences = te.pecah_kalimat(teks, min_len=25)
    if len(sentences) < 2:
        st.warning("Minimal dibutuhkan 2 kalimat untuk membangun graf.")
        return

    tfidf_mat, W, vocab = te.hitung_tfidf_cosine(sentences, zero_diag=False)
    G_awal, G_filt, df_kept, df_removed, _ = te.bangun_graf_kalimat(
        sentences, W, threshold=threshold, drop_isolates=False
    )
    scores = te.pagerank_berbobot(G_filt, damping=damping)
    df_rank, summary_df, top_nodes = te.buat_tabel_peringkat(
        sentences, G_filt, scores, top_k=top_k, threshold=threshold, drop_isolates=False
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Kalimat (Node)", f"{len(sentences)}")
    c2.metric("Dimensi TF-IDF", f"{tfidf_mat.shape[0]} × {tfidf_mat.shape[1]}")
    c3.metric(f"Sisi Dipertahankan (>= {threshold:.2f})", f"{G_filt.number_of_edges()}")
    c4.metric("Total Pasangan", f"{len(sentences)*(len(sentences)-1)//2}")

    tab1, tab2, tab3 = st.tabs([
        "🏆 Peringkat PageRank & Ringkasan",
        "🕸️ Graf Kalimat Interaktif",
        "🧮 Matriks TF-IDF & Cosine Similarity",
    ])

    with tab1:
        st.subheader(f"Ringkasan Ekstraktif (Top {top_k}): {judul}")
        paragraf = " ".join(summary_df["Isi Kalimat"].tolist())
        st.markdown(f'<div class="summary-pk">{paragraf}</div>', unsafe_allow_html=True)
        st.markdown("### Tabel Skor PageRank Setiap Kalimat")
        st.dataframe(df_rank, **WIDE)

    with tab2:
        html_net = te.render_vis_kalimat_html(
            G_filt, scores, top_nodes,
            f"Graph Kalimat Interaktif ({judul}) — Cosine >= {threshold:.2f}",
            threshold, mode="filtered", height=560,
        )
        components.html(html_net, height=570, scrolling=False)

    with tab3:
        lbls = [f"K{i+1}" for i in range(len(sentences))]
        if go is not None:
            fig = go.Figure(
                data=go.Heatmap(
                    z=np.round(W, 4), x=lbls, y=lbls, colorscale="YlGnBu",
                    text=np.round(W, 2), texttemplate="%{text}", zmin=0, zmax=1,
                )
            )
            fig.update_layout(title="Matriks Cosine Similarity Antar Kalimat", height=520, template="plotly_dark")
            st.plotly_chart(fig, **WIDE)
        else:
            fig, ax = plt.subplots(figsize=(7.6, 5.8))
            im = ax.imshow(W, cmap="YlGnBu", vmin=0, vmax=1)
            ax.set_xticks(range(len(lbls))); ax.set_yticks(range(len(lbls)))
            ax.set_xticklabels(lbls, fontsize=8.5, rotation=45); ax.set_yticklabels(lbls, fontsize=8.5)
            for i in range(len(lbls)):
                for j in range(len(lbls)):
                    ax.text(j, i, f"{W[i, j]:.2f}", ha="center", va="center",
                            fontsize=7.5, color="white" if W[i, j] > 0.55 else "#0f172a")
            fig.colorbar(im, ax=ax, label="Cosine Similarity", shrink=0.8)
            ax.set_title("Matriks Cosine Similarity Antar Kalimat")
            fig.tight_layout()
            st.pyplot(fig, **WIDE)
            plt.close(fig)
        st.markdown(f"**Daftar Sisi Terpilih (`>= {threshold:.2f}`)**")
        st.dataframe(df_kept, **WIDE, hide_index=True)


if __name__ == "__main__":
    render_page()
