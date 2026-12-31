"""
Halaman Streamlit: TextRank · Ringkasan Ekstraktif Dokumen dengan Filter Kemiripan.
Dapat dijalankan sebagai halaman di app gabungan maupun melalui app_textrank.py.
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


def _css():
    st.markdown(
        """
<style>
#MainMenu, footer {visibility: hidden;}
.hero-tr {
    padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.1rem;
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0891b2 100%);
    color: #f8fafc; box-shadow: 0 10px 28px rgba(15, 23, 42, .28);
}
.hero-tr h1 {margin: 0; font-size: 2rem; font-weight: 800;}
.hero-tr p {margin: .35rem 0 0; opacity: .92; font-size: .98rem;}
.summary-box {
    background: rgba(15, 23, 42, 0.72); border: 1px solid #38bdf8; border-radius: 14px;
    padding: 1.1rem 1.3rem; line-height: 1.7; font-size: 1.02rem;
}
</style>
""",
        unsafe_allow_html=True,
    )


def render_page():
    _css()
    st.markdown(
        """
<div class="hero-tr">
  <h1>📝 TextRank · Peringkasan Dokumen Ekstraktif</h1>
  <p>Pecah dokumen menjadi simpul kalimat, hitung bobot kemiripan TF-IDF &amp; Cosine Similarity (diagonal matriks <b>W = 0</b>),
  buang sisi lemah di bawah ambang batas (default <b>&lt; 0,20</b>) beserta simpul terisolasi, lalu hitung <b>PageRank berbobot</b>.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    df_crawl, csv_path = te.muat_daftar_crawling()

    with st.sidebar:
        st.header("⚙️ Pengaturan TextRank")
        sumber_mode = st.radio(
            "Sumber Dokumen",
            ["Dataset Hasil Crawling CSV", "URL Artikel Web", "Teks Manual"],
            index=0 if df_crawl is not None else 2,
            key="tr_sumber",
        )
        threshold = st.slider("Ambang batas sisi (hapus < ambang)", 0.00, 0.60, 0.20, 0.02, key="tr_thr")
        drop_isolates = st.checkbox("Buang simpul terisolasi (sesuai slide)", value=True, key="tr_iso")
        damping = st.slider("Damping factor (d)", 0.50, 0.95, 0.85, 0.05, key="tr_damp")
        top_k = st.slider("Jumlah kalimat ringkasan (Top-K)", 1, 10, 4, 1, key="tr_topk")

    judul_doc = "Artikel Berita"
    teks_sumber = ""
    url_dipakai = ""

    if sumber_mode == "Dataset Hasil Crawling CSV":
        if df_crawl is None:
            st.warning("File `Data crawling/df_berita_hasil_crawling.csv` tidak ditemukan di lingkungan ini. Menggunakan teks contoh berita.")
            teks_sumber = te.CONTOH_DOKUMEN_TEXTRANK
            judul_doc = "Plus-Minus dan Hal Penting Lain Soal Masker Kain yang Kini Wajib Dipakai"
        else:
            opsi = [f"[{i}] ({r['Kategori']}) {r['Judul Berita']}" for i, r in df_crawl.iterrows()]
            default_idx = 8 if len(opsi) > 8 else 0
            pilihan = st.selectbox("Pilih artikel dari hasil crawling kemarin:", opsi, index=default_idx, key="tr_pick_csv")
            idx_pilih = int(pilihan.split("]")[0][1:])
            row = df_crawl.iloc[idx_pilih]
            url_dipakai = str(row["Tautan"])
            judul_doc = str(row["Judul Berita"])
            st.caption(f"Sumber CSV: `{csv_path.name}` · URL: {url_dipakai}")
            if st.button("🚀 Crawl & Ringkas Artikel Ini", type="primary", key="tr_btn_csv"):
                with st.spinner("Mengambil konten artikel dari URL hasil crawling..."):
                    try:
                        judul_doc, pars = te.ambil_artikel_url(url_dipakai)
                        teks_sumber = " ".join(pars)
                        st.session_state["tr_cached_title"] = judul_doc
                        st.session_state["tr_cached_text"] = teks_sumber
                    except Exception as e:
                        st.error(f"Gagal mengambil artikel dari URL: {e}")
            teks_sumber = st.session_state.get("tr_cached_text", te.CONTOH_DOKUMEN_TEXTRANK if idx_pilih == 8 else "")
            if not teks_sumber and idx_pilih != 8:
                st.info("Klik tombol **Crawl & Ringkas Artikel Ini** di atas untuk menarik isi lengkap berita.")
                return
            judul_doc = st.session_state.get("tr_cached_title", judul_doc)
    elif sumber_mode == "URL Artikel Web":
        url_in = st.text_input(
            "Masukkan URL artikel berita",
            value="https://health.detik.com/berita-detikhealth/d-4966551/plus-minus-dan-hal-penting-lain-soal-masker-kain-yang-kini-wajib-dipakai",
            key="tr_url_in",
        )
        if st.button("🚀 Crawl & Ringkas URL", type="primary", key="tr_btn_url"):
            with st.spinner("Mengambil artikel..."):
                try:
                    t_out, pars = te.ambil_artikel_url(url_in)
                    st.session_state["tr_url_title"] = t_out
                    st.session_state["tr_url_text"] = " ".join(pars)
                except Exception as e:
                    st.error(f"Gagal mengunduh URL: {e}")
        teks_sumber = st.session_state.get("tr_url_text", te.CONTOH_DOKUMEN_TEXTRANK)
        judul_doc = st.session_state.get("tr_url_title", "Plus-Minus dan Hal Penting Lain Soal Masker Kain")
    else:
        judul_doc = st.text_input("Judul dokumen", value="Dokumen Contoh TextRank", key="tr_manual_title")
        teks_sumber = st.text_area("Tempel teks dokumen di sini", value=te.CONTOH_DOKUMEN_TEXTRANK, height=200, key="tr_manual_text")

    sentences = te.pecah_kalimat(teks_sumber, min_len=25)
    if len(sentences) < 2:
        st.warning("Dokumen terlalu pendek — minimal dibutuhkan 2 kalimat untuk membentuk graf.")
        return

    tfidf_mat, W, vocab = te.hitung_tfidf_cosine(sentences, zero_diag=True)
    G_awal, G_filt, df_kept, df_removed, isolates = te.bangun_graf_kalimat(
        sentences, W, threshold=threshold, drop_isolates=drop_isolates
    )
    scores_aktif = te.pagerank_berbobot(G_filt, damping=damping)
    df_rank, summary_df, top_nodes = te.buat_tabel_peringkat(
        sentences, G_filt, scores_aktif, top_k=top_k, threshold=threshold, drop_isolates=drop_isolates
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Simpul Awal", f"{G_awal.number_of_nodes()}")
    c2.metric("Sisi Awal (>0)", f"{G_awal.number_of_edges()}")
    c3.metric(f"Sisi Dibuang (<{threshold:.2f})", f"{len(df_removed)}")
    c4.metric("Simpul Aktif Akhir", f"{G_filt.number_of_nodes()}")
    c5.metric("Sisi Dipertahankan", f"{G_filt.number_of_edges()}")

    tab1, tab2, tab3, tab4 = st.tabs([
        "✨ Ringkasan & Keputusan",
        "🕸️ Graf Interaktif (Sebelum & Sesudah Filter)",
        "📊 Matriks Bobot W (Diagonal = 0)",
        "🧾 Daftar Kalimat & Sisi",
    ])

    with tab1:
        st.subheader(f"Ringkasan Ekstraktif: {judul_doc}")
        if summary_df.empty:
            st.warning("Semua sisi terhapus karena ambang batas terlalu tinggi. Turunkan ambang batas di sidebar.")
        else:
            paragraf = " ".join(summary_df["Isi Kalimat"].tolist())
            st.markdown(f'<div class="summary-box">{paragraf}</div>', unsafe_allow_html=True)
            st.markdown("**Kalimat terpilih (diurutkan sesuai alur asli dokumen):**")
            for _, r in summary_df.iterrows():
                st.markdown(f"- **`{r['Kalimat']}`** *(Skor = {r['Skor']:.4f})*: {r['Isi Kalimat']}")

        st.markdown("### Tabel Skor Akhir & Keputusan")
        st.dataframe(df_rank, **WIDE)

    with tab2:
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            st.markdown(f"**1. Graf Awal Sebelum Filter (`<{threshold:.2f}` ditandai merah)**")
            html_before = te.render_vis_kalimat_html(
                G_awal, {n: 1.0 / len(G_awal) for n in G_awal}, set(),
                f"Graf Awal ({G_awal.number_of_nodes()} Simpul, {G_awal.number_of_edges()} Sisi)",
                threshold, isolated_set=set(isolates), mode="before", height=520,
            )
            components.html(html_before, height=530, scrolling=False)
        with col_g2:
            st.markdown(f"**2. Graf TextRank Sesudah Filter (`>= {threshold:.2f}`)**")
            if G_filt.number_of_nodes() == 0:
                st.info("Tidak ada simpul tersisa setelah filter.")
            else:
                html_after = te.render_vis_kalimat_html(
                    G_filt, scores_aktif, top_nodes,
                    f"Graf Terfilter ({G_filt.number_of_nodes()} Simpul, {G_filt.number_of_edges()} Sisi)",
                    threshold, mode="filtered", height=520,
                )
                components.html(html_after, height=530, scrolling=False)

    with tab3:
        lbls = [f"K{i+1}" for i in range(len(sentences))]
        if go is not None:
            fig = go.Figure(
                data=go.Heatmap(
                    z=np.round(W, 4), x=lbls, y=lbls, colorscale="YlGnBu",
                    text=np.round(W, 2), texttemplate="%{text}", zmin=0, zmax=max(0.5, float(W.max())),
                )
            )
            fig.update_layout(
                title=f"Matriks Bobot Kemiripan W ({len(sentences)}×{len(sentences)}, Diagonal = 0, Vocab = {len(vocab)} kata)",
                height=540, template="plotly_dark",
            )
            st.plotly_chart(fig, **WIDE)
        else:
            fig, ax = plt.subplots(figsize=(8.8, 6.8))
            im = ax.imshow(W, cmap="YlGnBu", vmin=0, vmax=max(0.5, float(W.max())))
            ax.set_xticks(range(len(lbls))); ax.set_yticks(range(len(lbls)))
            ax.set_xticklabels(lbls, fontsize=8, rotation=45); ax.set_yticklabels(lbls, fontsize=8)
            for i in range(len(lbls)):
                for j in range(len(lbls)):
                    if W[i, j] >= threshold or i == j:
                        ax.text(j, i, "0" if i == j else f"{W[i, j]:.2f}", ha="center", va="center",
                                fontsize=7, color="white" if W[i, j] > 0.35 else "#0f172a")
            fig.colorbar(im, ax=ax, label="Bobot Kemiripan W", shrink=0.8)
            ax.set_title(f"Matriks Bobot Kemiripan W ({len(sentences)}x{len(sentences)}, Diagonal = 0)")
            fig.tight_layout()
            st.pyplot(fig, **WIDE)
            plt.close(fig)

    with tab4:
        st.markdown("**Daftar Seluruh Kalimat (`K1..Kn`)**")
        st.dataframe(pd.DataFrame({"Kalimat": lbls, "Isi Kalimat": sentences}), **WIDE, hide_index=True)
        c_k, c_r = st.columns(2)
        with c_k:
            st.markdown(f"**Sisi Dipertahankan (`>= {threshold:.2f}`)**")
            st.dataframe(df_kept, **WIDE, hide_index=True)
        with c_r:
            st.markdown(f"**Sisi Dibuang (`< {threshold:.2f}`)**")
            st.dataframe(df_removed, **WIDE, hide_index=True)


if __name__ == "__main__":
    render_page()
