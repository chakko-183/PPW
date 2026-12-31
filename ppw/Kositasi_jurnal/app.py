# =============================================================================
# SLR Studio — Dasbor Bibliometrik Berbasis Graf untuk SLR (tema gelap)
# Tampilan utama: Topik bawaan (Cyberbullying, Ujaran Kebencian & Sarkasme)
# Dilengkapi sesuai PPT Analisis Bibliometrik Berbasis Graf untuk SLR:
#   - 5 Relasi: Sitasi langsung, Ko-sitasi (referensi & jurnal), Kopling bibliografis,
#               Ko-kata kunci (+ sinonim & rata-rata tahun), Ko-penulisan
#   - Metrik Jaringan (Degree, Weighted Degree, Betweenness, Modularity, Density)
#   - Deteksi & Penamaan Klaster Louvain + Uji Sensitivitas Ambang (k, w, s)
#   - Input / Unggah File Jurnal (CSV Scopus/WoS/SLR, RIS, BibTeX, JSON) + OpenAlex API
#   - Pelaporan Naskah: Generator Paragraf Metode, 6 Keterbatasan, & Daftar Periksa 10 Butir
# =============================================================================
import inspect
import json
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="SLR Studio · Analisis Bibliometrik",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from bibliometrik_engine import (  # noqa: E402
    DEFAULT_SYNONYMS,
    build_coauthorship_network,
    build_graph_for_metrics,
    build_keyword_network,
    build_pdf_zip,
    build_tables_from_mentah,
    build_vis_network_html,
    compute_network_metrics,
    export_graph_bytes,
    fetch_openalex_references,
    find_open_access_pdf,
    generate_analysis_pdf_report,
    norm_doi,
    parse_uploaded_file,
    sensitivity_table,
)

DATA = BASE / "data"
if not (DATA / "hasil_slr").exists() and (BASE / "hasil_slr").exists():
    DATA = BASE

FIT = {"width": "stretch"} if "width" in inspect.signature(st.dataframe).parameters \
    else {"use_container_width": True}
ACC = ["#8b5cf6", "#22d3ee", "#f472b6", "#34d399", "#fbbf24", "#60a5fa", "#fb7185", "#a78bfa", "#38bdf8", "#f97316"]

st.markdown("""
<style>
#MainMenu, footer {visibility:hidden}
header[data-testid="stHeader"] {background:rgba(10,14,26,.9); backdrop-filter:blur(10px); border-bottom:1px solid #1d2846}
.block-container {padding-top:1.4rem; max-width:1300px}
.stApp {background: radial-gradient(1100px 560px at 8% -8%, #1b1550 0%, transparent 60%),
        radial-gradient(900px 480px at 100% 0%, #052f3d 0%, transparent 55%), #0a0e1a}
section[data-testid="stSidebar"] {background:#0c1222; border-right:1px solid #1d2846}
.hero {padding:30px 34px; border-radius:22px; border:1px solid #2b3760; margin-bottom:20px;
       background:linear-gradient(135deg,rgba(139,92,246,.26),rgba(34,211,238,.10) 58%,rgba(244,114,182,.14))}
.hero h1 {margin:0; font-size:2.25rem; font-weight:800; letter-spacing:.2px;
          background:linear-gradient(90deg,#c4b5fd,#67e8f9 55%,#f9a8d4); -webkit-background-clip:text;
          -webkit-text-fill-color:transparent}
.hero p {margin:.5rem 0 0; color:#b2bcd8; font-size:1.02rem; max-width:900px}
.kpi {padding:16px 18px; border-radius:16px; border:1px solid #243051; height:100%;
      background:linear-gradient(160deg,rgba(18,26,46,.96),rgba(30,22,78,.5))}
.kpi .v {font-size:1.85rem; font-weight:750; color:#eef0ff; line-height:1.15}
.kpi .l {font-size:.74rem; letter-spacing:.09em; text-transform:uppercase; color:#8c98bd}
.kpi .h {font-size:.8rem; color:#8c98bd; margin-top:2px}
.card {padding:16px 20px; border-radius:16px; border:1px solid #243051; background:rgba(18,26,46,.78)}
.pill {display:inline-block; padding:3px 11px; border-radius:999px; font-size:.76rem; margin:0 6px 6px 0;
       border:1px solid #2b3760; color:#b2bcd8; background:#0f1730}
.finding {padding:14px 18px; border-radius:14px; border-left:4px solid #8b5cf6;
          background:rgba(139,92,246,.09); margin-bottom:10px}
.badge-custom {display:inline-block; padding:4px 10px; border-radius:999px; font-size:.75rem; font-weight:600;
               background:rgba(34,211,238,.14); border:1px solid rgba(34,211,238,.4); color:#67e8f9; margin-bottom:8px}
.stDownloadButton>button, .stButton>button {border-radius:12px; border:1px solid #3d3194; font-weight:600;
          background:linear-gradient(135deg,#8b5cf6,#4f46e5); color:#fff}
.stDownloadButton>button:hover, .stButton>button:hover {filter:brightness(1.12); border-color:#a78bfa}
button[data-baseweb="tab"] {font-weight:600}
div[data-testid="stSidebar"] div[role="radiogroup"] label {padding:7px 10px; border-radius:10px}
div[data-testid="stSidebar"] div[role="radiogroup"] label:hover {background:#16203b}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data --------
def _stamp(p):
    return p.stat().st_mtime if p.exists() else 0


@st.cache_data(show_spinner=False)
def _csv(path, stamp):
    p = Path(path)
    return pd.read_csv(p, encoding="utf-8-sig") if p.exists() else pd.DataFrame()


def csv(rel):
    p = DATA / rel
    return _csv(str(p), _stamp(p))


@st.cache_data(show_spinner=False)
def _mentah_file(path, stamp):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"papers": {}, "nodes": {}}


def get_mentah():
    custom = st.session_state.get("custom_dataset")
    if custom is not None:
        return custom["mentah"]
    p = DATA / "hasil_graf" / "referensi_mentah.json"
    return _mentah_file(str(p), _stamp(p))


def html_gelap(name):
    if st.session_state.get("custom_dataset") is not None:
        return ""
    p = DATA / "hasil_graf" / name
    return _html_gelap(str(p), _stamp(p))


@st.cache_data(show_spinner=False)
def _html_gelap(path, stamp):
    """Muat graf vis-network buatan referensi_graf.py dan paksa tema gelap."""
    p = Path(path)
    if not p.exists():
        return ""
    h = p.read_text(encoding="utf-8")
    h = h.replace("</head>", "<style>body{background:#0a0e1a!important;color:#e6e9f2!important}"
                  "#h{background:#121a2e!important;color:#e6e9f2!important;border-bottom:1px solid #243051}"
                  "#g{height:calc(100vh - 42px)!important}</style></head>", 1)
    h = h.replace("font:{size:11}", "font:{size:11,color:'#dfe6f5'}")
    h = h.replace("color:{opacity:.5}", "color:{color:'#6b7a99',opacity:.55}")
    return h


def show_html(h, height=700):
    if hasattr(st, "iframe"):
        st.iframe(h, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(h, height=height)


def vnorm(v):
    return re.sub(r"[^a-z0-9]+", " ", (v or "").lower()).strip()


def jurnal_kosita(D, exclude=()):
    """Ko-sitasi level jurnal dari dict mentah (bekerja pada data bawaan maupun file upload)."""
    papers, nodes = D.get("papers", {}), D.get("nodes", {})
    ex = {vnorm(e) for e in exclude}
    disp, pair, cnt = {}, Counter(), Counter()
    for _, p in papers.items():
        vs = set()
        for r in p.get("refs", []):
            v = (nodes.get(r) or {}).get("venue") or ""
            k = vnorm(v)
            if k and k not in ex:
                disp.setdefault(k, v.strip())
                vs.add(k)
                cnt[k] += 1
        for a, b in combinations(sorted(vs), 2):
            pair[(a, b)] += 1
    strength, part = Counter(), {}
    for (a, b), w in pair.items():
        strength[a] += w
        strength[b] += w
        part.setdefault(a, Counter())[b] = w
        part.setdefault(b, Counter())[a] = w
    rows = [{"jurnal": disp[k], "kekuatan": s, "mitra": len(part[k]), "dikutip": cnt[k],
             "mitra_terkuat": disp[part[k].most_common(1)[0][0]], "kosita_terkuat": part[k].most_common(1)[0][1]}
            for k, s in strength.most_common()]
    pairs = [(disp[a], disp[b], w) for (a, b), w in pair.most_common()]
    partners = {disp[k]: [(disp[x], w) for x, w in c.most_common()] for k, c in part.items()}
    return pd.DataFrame(rows), pd.DataFrame(pairs, columns=["A", "B", "kosita"]), partners


def kpi(col, label, value, hint=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="h">{hint}</div></div>', unsafe_allow_html=True)


def dark(fig, h=360):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=h, margin=dict(l=10, r=10, t=46, b=10), font=dict(color="#e6e9f2"), colorway=ACC)
    return fig


def cut(s, n=48):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def doi_link(d):
    return f"https://doi.org/{d}" if isinstance(d, str) and d else None


def plot_network_plotly(G, cluster_map=None, color_mode="cluster", height=600, label_top=18):
    """Render graf NetworkX interaktif dengan Plotly (warna klaster Louvain atau rata-rata tahun)."""
    if G.number_of_nodes() == 0:
        return None
    pos = nx.spring_layout(G, seed=42, k=1.15 / max(len(G) ** 0.5, 1), weight="weight")
    fig = go.Figure()
    for a, b, d in G.edges(data=True):
        w = d.get("weight", 1)
        la = cut(G.nodes[a].get("label", a), 30)
        lb = cut(G.nodes[b].get("label", b), 30)
        fig.add_trace(go.Scatter(
            x=[pos[a][0], pos[b][0], None], y=[pos[a][1], pos[b][1], None], mode="lines",
            line=dict(width=0.6 + min(w, 12) * 0.32, color="rgba(139,150,190,.35)"),
            hoverinfo="text", text=f"{la} ↔ {lb} (bobot {w})", showlegend=False,
        ))

    wdeg = {n: G.degree(n, weight="weight") for n in G.nodes()}
    top_nodes = {n for n, _ in sorted(wdeg.items(), key=lambda x: -x[1])[:label_top]}
    nodes_list = list(G.nodes())
    xs = [pos[n][0] for n in nodes_list]
    ys = [pos[n][1] for n in nodes_list]
    sizes = [11 + min(wdeg[n], 40) ** 0.5 * 3.0 for n in nodes_list]
    texts = [cut(G.nodes[n].get("label", n), 24) if n in top_nodes else "" for n in nodes_list]

    if color_mode == "year":
        vals = [G.nodes[n].get("avg_year") or pd.to_numeric(G.nodes[n].get("tahun", None), errors="coerce") for n in nodes_list]
        valid = [v for v in vals if v is not None and pd.notna(v)]
        fill_v = sum(valid) / len(valid) if valid else 2023
        cvals = [v if (v is not None and pd.notna(v)) else fill_v for v in vals]
        htexts = [f"{G.nodes[n].get('label', n)}<br>bobot: {wdeg[n]} · rata tahun: {cvals[i]:.1f}"
                  for i, n in enumerate(nodes_list)]
        marker = dict(size=sizes, color=cvals, colorscale="Plasma", showscale=True,
                      colorbar=dict(title="Tahun", thickness=12), line=dict(width=0.8, color="#0a0e1a"), opacity=0.95)
    else:
        cids = [(cluster_map or {}).get(n, 1) for n in nodes_list]
        colors = [ACC[(c - 1) % len(ACC)] for c in cids]
        htexts = [f"{G.nodes[n].get('label', n)}<br>klaster #{cids[i]} · weighted degree: {wdeg[n]}"
                  for i, n in enumerate(nodes_list)]
        marker = dict(size=sizes, color=colors, line=dict(width=0.8, color="#0a0e1a"), opacity=0.95)

    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers+text", text=texts, textposition="top center",
        textfont=dict(size=9.5, color="#dfe6f5"), hovertext=htexts, hoverinfo="text",
        marker=marker, showlegend=False,
    ))
    fig.update_layout(xaxis=dict(visible=False), yaxis=dict(visible=False))
    return dark(fig, height)


# ----------------------------------------------------------- muat dataset aktif --
custom_ds = st.session_state.get("custom_dataset")
IS_CUSTOM = custom_ds is not None

if IS_CUSTOM:
    G = custom_ds["G"]
    NODES = custom_ds["NODES"]
    REL = custom_ds["REL"]
    PP = custom_ds["PP"]
    KP = custom_ds["KP"]
    K2 = custom_ds["K2"]
    JR = custom_ds["JR"]
    LOG = pd.DataFrame([{"database": custom_ds["format"], "jumlah_hasil": custom_ds["stats"]["total_mentah"]}])
    UL = pd.DataFrame()
    GAGAL = pd.DataFrame()
else:
    G = csv("hasil_slr/hasil_gabungan.csv")
    LOG = csv("hasil_slr/log_pencarian.csv")
    UL = csv("pdf_slr/log_unduh.csv")
    GAGAL = csv("pdf_slr/daftar_referensi_gagal.csv")
    NODES = csv("hasil_graf/nodes.csv")
    REL = csv("hasil_graf/relasi_paper_paper.csv")
    PP = csv("hasil_graf/hubungan_per_paper.csv")
    KP = csv("hasil_graf/kosita_pasangan.csv")
    K2 = csv("hasil_graf/kosita_2mitra.csv")
    JR = csv("hasil_graf/jurnal_peringkat_kosita.csv")

MENTAH = get_mentah()

PAGES = [
    "🏠 Beranda",
    "📥 Input File Jurnal",
    "📚 Korpus",
    "🏆 Ko-sitasi Jurnal",
    "🔗 Paper–Paper",
    "🧬 Referensi & Sitasi",
    "🏷️ Ko-kata Kunci",
    "👥 Ko-penulisan",
    "📐 Metrik & Klaster",
    "📄 Unduh PDF & Gagal",
    "ℹ️ Metode & Pelaporan",
]

with st.sidebar:
    st.markdown("### 🕸️ SLR Studio")
    if IS_CUSTOM:
        st.markdown(f'<span class="badge-custom">📂 File: {cut(custom_ds["filename"], 24)}</span>', unsafe_allow_html=True)
        if st.button("↩️ Kembali ke Data Bawaan", **FIT):
            st.session_state.pop("custom_dataset", None)
            st.rerun()
    else:
        st.caption("Multi-label · Cyberbullying · Hate speech · Sarcasm")
    page = st.radio("Menu", PAGES, key="slr_page", label_visibility="collapsed")
    st.divider()
    n_refs_sb = int((~NODES["di_korpus"]).sum()) if len(NODES) and "di_korpus" in NODES.columns else 0
    st.caption(f"Korpus **{len(G)}** artikel · **{n_refs_sb:,}** referensi unik")
    st.caption("Sumber: " + (custom_ds["format"] if IS_CUSTOM else "Scopus · OpenAlex · Unpaywall"))

if G.empty and page != PAGES[1]:
    st.error("Data tidak ditemukan.")
    st.markdown(f"App mencari: `{DATA / 'hasil_slr' / 'hasil_gabungan.csv'}`")
    st.info("Buka menu **📥 Input File Jurnal** untuk mengunggah file CSV / RIS / BibTeX / JSON, "
            "atau pastikan folder `hasil_slr/`, `hasil_graf/`, dan `pdf_slr/` tersedia.")
    st.stop()


# ================================================================== BERANDA ======
if page == PAGES[0]:
    if IS_CUSTOM:
        st.markdown(f"""<div class="hero"><h1>Peta Bibliometrik · {custom_ds["filename"]}</h1>
        <p>Analisis bibliometrik berbasis graf untuk file jurnal yang diunggah ({custom_ds["format"]}):
        statistik deskriptif, sitasi langsung, ko-sitasi, kopling bibliografis, ko-kata kunci,
        ko-penulisan, serta metrik jaringan & klaster Louvain.</p></div>""", unsafe_allow_html=True)
    else:
        st.markdown("""<div class="hero"><h1>Peta Ko-sitasi Jurnal</h1>
        <p>Systematic literature review klasifikasi <b>multi-label</b> untuk mendeteksi cyberbullying, ujaran kebencian,
        dan sarkasme pada komentar TikTok/X dengan metode <b>hybrid</b> (IndoBERT + BiLSTM / fitur leksikal):
        korpus, referensi, graf sitasi, ko-sitasi jurnal, ko-kata kunci, ko-penulisan, dan klaster Louvain.</p></div>""",
                    unsafe_allow_html=True)

    n_ref = int((~NODES["di_korpus"]).sum()) if len(NODES) and "di_korpus" in NODES.columns else 0
    ok = int((UL["status"] == "berhasil").sum()) if len(UL) and "status" in UL.columns else 0
    has_abs = (G["abstract"].fillna("").astype(str).str.strip() != "").mean() if "abstract" in G.columns and len(G) else 0.0

    c = st.columns(5)
    yr_vals = pd.to_numeric(G["year"], errors="coerce").dropna().astype(int) if "year" in G.columns else pd.Series([], dtype=int)
    yr_span = f"{yr_vals.min()}–{yr_vals.max()}" if len(yr_vals) else "—"
    kpi(c[0], "Artikel korpus", len(G), f"{'Upload' if IS_CUSTOM else 'Scopus'} {yr_span}")
    kpi(c[1], "Referensi unik", f"{n_ref:,}", f"{int(len(REL))} relasi paper–paper")
    kpi(c[2], "Jurnal di referensi", f"{len(JR):,}", "dihitung ko-sitasinya")
    if len(UL):
        kpi(c[3], "PDF diperoleh", f"{ok}/{len(UL)}", f"{ok / max(len(UL), 1):.0%} legal / open access")
    else:
        n_src = int(G["journal"].fillna("").astype(str).replace("", pd.NA).dropna().nunique()) if "journal" in G.columns else 0
        kpi(c[3], "Sumber terbit", f"{n_src:,}", "jurnal / prosiding korpus")
    kpi(c[4], "Punya abstrak", f"{has_abs:.0%}", "Upload" if IS_CUSTOM else "OpenAlex / S2")
    st.write("")

    a, b = st.columns([1.05, 1])
    with a:
        ident = int(LOG[LOG["database"] != "Gabungan"]["jumlah_hasil"].sum()) if len(LOG) else len(G)
        st.markdown("#### Alur PRISMA")
        if len(UL):
            y_pr = ["Teridentifikasi (Scopus)", "Setelah hapus duplikat", "Laporan dicari", "Laporan diperoleh (PDF)"]
            x_pr = [ident, len(G), len(UL), ok]
        else:
            n_with_ref = sum(1 for p in MENTAH.get("papers", {}).values() if p.get("refs"))
            y_pr = ["Rekaman teridentifikasi", "Setelah hapus duplikat", "Punya abstrak", "Punya daftar referensi"]
            x_pr = [ident, len(G), int(round(has_abs * len(G))), n_with_ref]
        fig = go.Figure(go.Funnel(y=y_pr, x=x_pr, textinfo="value+percent initial", marker=dict(color=ACC[:4])))
        st.plotly_chart(dark(fig, 330), **FIT)
    with b:
        st.markdown("#### Tren publikasi per tahun")
        if len(yr_vals):
            yc = yr_vals.value_counts().sort_index().reset_index()
            yc.columns = ["tahun", "artikel"]
            st.plotly_chart(dark(px.bar(yc, x="tahun", y="artikel", text="artikel"), 330), **FIT)
        else:
            st.info("Kolom tahun tidak tersedia pada dataset ini.")

    # Analisis Deskriptif tambahan sesuai PPT Slide 15: Sumber terbit utama & Penulis produktif
    st.markdown("#### Analisis deskriptif korpus (Slide 15)")
    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**Sumber terbit utama (jurnal / prosiding di korpus)**")
        if "journal" in G.columns:
            js = G["journal"].fillna("").astype(str).str.strip()
            js = js[js != ""].value_counts().head(10).reset_index()
            js.columns = ["jurnal", "artikel"]
            if len(js):
                js["label"] = js["jurnal"].map(lambda s: cut(s, 42))
                fig_j = px.bar(js[::-1], x="artikel", y="label", orientation="h", text="artikel",
                               hover_data={"jurnal": True, "label": False}, color="artikel",
                               color_continuous_scale=["#312e81", "#8b5cf6", "#22d3ee"])
                fig_j.update_layout(coloraxis_showscale=False, yaxis_title=None, xaxis_title="Jumlah artikel")
                st.plotly_chart(dark(fig_j, 330), **FIT)
            else:
                st.caption("Tidak ada nama jurnal/sumber terbit yang tercatat.")
    with d2:
        st.markdown("**Penulis paling produktif**")
        _, df_auth_home, _, _ = build_coauthorship_network(G)
        if len(df_auth_home):
            top_a = df_auth_home.head(10).copy()
            fig_a = px.bar(top_a[::-1], x="jumlah_paper", y="penulis", orientation="h", text="jumlah_paper",
                           color="jumlah_paper", color_continuous_scale=["#312e81", "#8b5cf6", "#f472b6"])
            fig_a.update_layout(coloraxis_showscale=False, yaxis_title=None, xaxis_title="Jumlah artikel")
            st.plotly_chart(dark(fig_a, 330), **FIT)
        else:
            st.caption("Kolom penulis tidak tersedia pada dataset ini.")

    st.markdown("#### Temuan utama")
    top = JR.iloc[0] if len(JR) else None
    refs = NODES[~NODES["di_korpus"]].sort_values("dikutip_oleh_korpus", ascending=False).head(3) if len(NODES) and "di_korpus" in NODES.columns else pd.DataFrame()
    if top is not None:
        st.markdown(f'<div class="finding">🏆 Jurnal dengan ko-sitasi tertinggi: <b>{top["jurnal"]}</b> '
                    f'(kekuatan {int(top["total_kekuatan_kosita"])}, {int(top["jumlah_jurnal_mitra"])} jurnal mitra). '
                    f'Catatan: arXiv adalah server preprint — kecualikan di tab Ko-sitasi Jurnal bila ingin hanya jurnal/konferensi.</div>',
                    unsafe_allow_html=True)
    for _, r in refs.iterrows():
        st.markdown(f'<div class="finding">📌 <b>{cut(r["judul"], 90)}</b> ({r["tahun"]}) — dikutip '
                    f'<b>{int(r["dikutip_oleh_korpus"])}×</b> oleh korpus</div>', unsafe_allow_html=True)
    if top is None and refs.empty:
        st.info("Dataset ini belum memiliki daftar referensi. Buka menu **📥 Input File Jurnal** untuk mengambil referensi otomatis via OpenAlex berdasarkan DOI.")


# ========================================================= INPUT FILE JURNAL =====
elif page == PAGES[1]:
    st.markdown("## 📥 Input / Unggah File Jurnal")
    st.caption("Unggah dataset jurnal Anda sendiri untuk dianalisis dengan 5 relasi bibliometrik & metrik jaringan. "
               "Tampilan bawaan (topik Cyberbullying, Ujaran Kebencian & Sarkasme) tetap tersimpan dan bisa dikembalikan kapan saja.")

    with st.expander("ℹ️ Format file yang didukung (sesuai PPT Tahap 2–6)", expanded=False):
        st.markdown("""
- **CSV (`.csv`)** — Ekspor langsung dari **Scopus** (*Title, Authors, Year, Source title, DOI, Abstract, Author Keywords, Index Keywords, References*), Web of Science, OpenAlex, atau format `hasil_gabungan.csv`.
  - Jika CSV memiliki kolom **`References`** (seperti ekspor Scopus CSV + references), graf sitasi, ko-sitasi, dan kopling langsung terbentuk otomatis!
- **RIS (`.ris`)** — Ekspor standar dari Scopus, WoS, Mendeley, Zotero, atau Rayyan.
- **BibTeX (`.bib`)** — Ekspor referensi `.bib`.
- **JSON (`.json`)** — Format `referensi_mentah.json` (`papers` + `nodes`).
- Duplikat otomatis dihapus berdasarkan **DOI** lalu **judul yang dinormalisasi** (Slide 12).
""")

    up = st.file_uploader("Pilih file jurnal (CSV, RIS, BibTeX, atau JSON)", type=["csv", "ris", "bib", "json"])
    if up is not None:
        if st.button("🚀 Muat & Analisis File Ini", type="primary"):
            df_u, mentah_u, stats_u, fmt_u = parse_uploaded_file(up.name, up.getvalue())
            if df_u.empty:
                st.error("File tidak mengandung baris artikel yang valid (pastikan kolom judul/title tersedia).")
            else:
                nodes_u, rel_u, pp_u, kp_u, k2_u, jr_u = build_tables_from_mentah(mentah_u)
                st.session_state["custom_dataset"] = {
                    "filename": up.name, "format": fmt_u, "stats": stats_u,
                    "G": df_u, "mentah": mentah_u,
                    "NODES": nodes_u, "REL": rel_u, "PP": pp_u, "KP": kp_u, "K2": k2_u, "JR": jr_u,
                }
                st.success(f"Berhasil memuat **{up.name}** ({fmt_u}): {stats_u['total_mentah']} rekaman → "
                           f"{stats_u['duplikat_dihapus']} duplikat dihapus → **{stats_u['total_unik']} artikel unik**.")
                st.rerun()

    st.divider()
    if IS_CUSTOM:
        ds = st.session_state["custom_dataset"]
        st.markdown(f"#### 📂 Dataset aktif: `{ds['filename']}` ({ds['format']})")
        c = st.columns(4)
        kpi(c[0], "Rekaman mentah", ds["stats"]["total_mentah"])
        kpi(c[1], "Duplikat dihapus", ds["stats"]["duplikat_dihapus"], "DOI + judul normal")
        kpi(c[2], "Artikel unik", ds["stats"]["total_unik"])
        n_with_ref = sum(1 for p in ds["mentah"].get("papers", {}).values() if p.get("refs"))
        kpi(c[3], "Punya referensi", f"{n_with_ref}/{len(ds['G'])}", "untuk graf sitasi")
        st.write("")

        # Opsi ambil referensi via OpenAlex jika belum ada atau ingin melengkapi
        has_dois = int((ds["G"]["doi"].fillna("").astype(str).str.strip() != "").sum()) if "doi" in ds["G"].columns else 0
        if has_dois > 0:
            st.markdown("#### 🌐 Ekstraksi Referensi Otomatis (OpenAlex API — Slide 13)")
            st.caption(f"Terdeteksi **{has_dois}** artikel memiliki DOI. Jika file CSV/RIS belum memuat daftar referensi, "
                       "klik tombol di bawah untuk mengambil daftar referensi & venue secara otomatis dari OpenAlex (gratis).")
            c1, c2 = st.columns([2, 1])
            maks_oa = c1.slider("Maksimal artikel diambil referensinya", 5, min(max(len(ds["G"]), 5), 100), min(len(ds["G"]), 40))
            if c2.button("🔎 Ambil Referensi OpenAlex", **FIT):
                bar = st.progress(0.0, text="Menghubungi OpenAlex API…")
                new_mentah = fetch_openalex_references(
                    ds["G"],
                    progress_cb=lambda f, msg: bar.progress(min(max(f, 0.0), 1.0), text=msg),
                    max_papers=int(maks_oa),
                )
                bar.empty()
                nodes_u, rel_u, pp_u, kp_u, k2_u, jr_u = build_tables_from_mentah(new_mentah)
                ds.update({"mentah": new_mentah, "NODES": nodes_u, "REL": rel_u, "PP": pp_u, "KP": kp_u, "K2": k2_u, "JR": jr_u})
                st.session_state["custom_dataset"] = ds
                st.success(f"Selesai! Diperoleh **{int((~nodes_u['di_korpus']).sum())}** referensi unik dan **{len(jr_u)}** jurnal.")
                st.rerun()

        st.markdown("#### Pratinjau data terunggah")
        cols_show = [x for x in ["year", "title", "journal", "authors", "doi", "keywords"] if x in ds["G"].columns]
        st.dataframe(ds["G"][cols_show].head(25), hide_index=True, **FIT)

        b1, b2, b3 = st.columns(3)
        b1.download_button("⬇️ Unduh Korpus Bersih (CSV)", ds["G"].to_csv(index=False).encode("utf-8-sig"),
                           "korpus_bersih.csv", "text/csv", **FIT)
        b2.download_button("⬇️ Unduh Referensi (JSON)", json.dumps(ds["mentah"], ensure_ascii=False, indent=2).encode("utf-8"),
                           "referensi_mentah.json", "application/json", **FIT)
        if b3.button("↩️ Kembali ke Data Bawaan (Topik Saya)", **FIT):
            st.session_state.pop("custom_dataset", None)
            st.rerun()
    else:
        st.info("Saat ini aplikasi menampilkan **Dataset Bawaan (63 artikel — Topik Cyberbullying, Ujaran Kebencian & Sarkasme)**. "
                "Unggah file CSV/RIS/BibTeX/JSON di atas jika ingin menganalisis kumpulan jurnal lain.")


# =================================================================== KORPUS ======
elif page == PAGES[2]:
    st.markdown("## 📚 Korpus artikel")
    c = st.columns([2, 1, 1])
    q = c[0].text_input("🔍 Cari judul / abstrak")
    yr_s = pd.to_numeric(G["year"], errors="coerce").dropna().astype(int) if "year" in G.columns else pd.Series([], dtype=int)
    v = G.copy()
    if len(yr_s) and yr_s.min() < yr_s.max():
        yr = c[1].slider("Tahun", int(yr_s.min()), int(yr_s.max()), (int(yr_s.min()), int(yr_s.max())))
        v_yr = pd.to_numeric(v["year"], errors="coerce")
        v = v[v_yr.isna() | ((v_yr >= yr[0]) & (v_yr <= yr[1]))]
    else:
        c[1].caption("Rentang tahun tunggal / kosong")
    jr_opts = sorted(G["journal"].fillna("").astype(str).replace("", pd.NA).dropna().unique()) if "journal" in G.columns else []
    jr = c[2].multiselect("Jurnal", jr_opts)
    if q:
        v = v[v["title"].fillna("").astype(str).str.contains(q, case=False) |
              v["abstract"].fillna("").astype(str).str.contains(q, case=False)]
    if jr:
        v = v[v["journal"].isin(jr)]
    st.caption(f"{len(v)} dari {len(G)} artikel")
    t = v.assign(DOI=v["doi"].map(doi_link))[[col for col in ["year", "title", "journal", "authors", "DOI"] if col in v.columns or col == "DOI"]]
    st.dataframe(t, hide_index=True, column_config={"DOI": st.column_config.LinkColumn("DOI", display_text=r"https://doi\.org/(.*)")}, **FIT)
    st.download_button("⬇️ CSV (terfilter)", v.to_csv(index=False).encode("utf-8-sig"), "korpus.csv", "text/csv")
    if len(v):
        st.markdown("#### Baca abstrak")
        pick = st.selectbox("Artikel", v["title"].tolist())
        r = v[v["title"] == pick].iloc[0]
        yr_txt = int(r["year"]) if pd.notna(pd.to_numeric(r.get("year"), errors="coerce")) else "—"
        abs_txt = r["abstract"] if isinstance(r.get("abstract"), str) and r["abstract"].strip() else "<i>Abstrak tidak tersedia.</i>"
        st.markdown(f'<div class="card"><b>{r["title"]}</b><br><span style="color:#8c98bd">{r.get("authors", "")} · {r.get("journal", "")} · {yr_txt}</span>'
                    f'<br><br>{abs_txt}</div>', unsafe_allow_html=True)
        # Tombol unduh PDF langsung bila file lokal tersedia di pdf_slr/
        r_doi = norm_doi(r.get("doi", ""))
        matched_pdf = None
        if not IS_CUSTOM and len(UL) and "file" in UL.columns and r_doi:
            m_ul = UL[(UL["status"] == "berhasil") & (UL["doi"].fillna("").map(norm_doi) == r_doi)]
            if len(m_ul) and isinstance(m_ul.iloc[0]["file"], str):
                cand = DATA / "pdf_slr" / m_ul.iloc[0]["file"]
                if cand.exists():
                    matched_pdf = cand
        st.write("")
        if matched_pdf is not None:
            st.download_button(f"⬇️ Unduh PDF Artikel ({matched_pdf.name})", matched_pdf.read_bytes(),
                               matched_pdf.name, "application/pdf")
        elif r_doi:
            st.caption(f"📄 PDF lokal belum tersedia. Cek unduhan Open Access di menu **📄 Unduh PDF & Gagal** atau buka DOI: https://doi.org/{r_doi}")


# ============================================================= KO-SITASI JURNAL ==
elif page == PAGES[3]:
    st.markdown("## 🏆 Ko-sitasi jurnal")
    st.caption("Dua jurnal **ko-sitasi** bila dikutip bersama oleh artikel korpus yang sama. "
               "Kekuatan jurnal = jumlah artikel korpus yang mengutipnya bersama jurnal lain, dijumlah ke semua mitra.")
    if JR.empty:
        st.warning("Belum ada data ko-sitasi jurnal. Jika Anda mengunggah file tanpa kolom `References`, "
                   "buka **📥 Input File Jurnal** lalu klik **🔎 Ambil Referensi OpenAlex**.")
        st.stop()
    allv = sorted(JR["jurnal"].tolist())
    ex = st.multiselect("Kecualikan venue (mis. preprint)", allv, default=[],
                        help="💡 arXiv = server preprint, bukan jurnal. Coba kecualikan untuk peringkat 'jurnal sungguhan'.")
    R, P, PART = jurnal_kosita(MENTAH, tuple(ex))
    if R.empty:
        st.info("Tidak ada pasangan ko-sitasi jurnal tersisa setelah pengecualian.")
        st.stop()
    tab = st.tabs(["Peringkat", "Jaringan jurnal", "2 mitra ko-sitasi", "Pasangan teratas"])
    with tab[0]:
        max_n = max(min(len(R), 40), 1)
        n = max_n if max_n <= 5 else st.slider("Tampilkan N jurnal", 5, max_n, min(15, max_n))
        v = R.head(n).copy()
        v["label"] = v["jurnal"].map(lambda s: cut(s, 46))
        fig = px.bar(v[::-1], x="kekuatan", y="label", orientation="h", color="kekuatan",
                     color_continuous_scale=["#312e81", "#8b5cf6", "#22d3ee"],
                     hover_data={"jurnal": True, "mitra": True, "mitra_terkuat": True, "label": False})
        fig.update_layout(coloraxis_showscale=False, yaxis_title=None, xaxis_title="Total kekuatan ko-sitasi")
        st.plotly_chart(dark(fig, 110 + 30 * n), **FIT)
        st.dataframe(R.rename(columns={"kekuatan": "total_kekuatan", "mitra": "jumlah_mitra", "dikutip": "dikutip_korpus",
                                       "kosita_terkuat": "kosita_dgn_mitra_terkuat"}), hide_index=True, **FIT)
        st.download_button("⬇️ CSV peringkat", R.to_csv(index=False).encode("utf-8-sig"), "peringkat_kosita_jurnal.csv", "text/csv")
    with tab[1]:
        c = st.columns([1.2, 1.2, 1.2])
        max_top = max(min(len(R), 60), 2)
        topn = max_top if max_top <= 10 else c[0].slider("Jumlah jurnal pada graf", 10, max_top, min(30, max_top))
        max_w = max(int(P["kosita"].max()), 2) if len(P) else 2
        minw = c[1].slider("Ko-sitasi minimal (garis)", 1, min(max_w, 15), min(3, max_w))
        mode_jr = c[2].radio("Tampilan graf", ["Interaktif (vis-network)", "Plotly"], horizontal=True, key="jr_vis_mode")
        sel = R.head(topn)["jurnal"].tolist()
        S = set(sel)
        g = nx.Graph()
        g.add_nodes_from(sel)
        for a, b, w in P.itertuples(index=False):
            if a in S and b in S and w >= minw:
                g.add_edge(a, b, weight=w)
        if mode_jr == "Interaktif (vis-network)":
            g_vis = g.copy()
            g_vis.remove_nodes_from(list(nx.isolates(g_vis)))
            for n in g_vis.nodes():
                g_vis.nodes[n]["label"] = n
            _, _, cl_jr = compute_network_metrics(g_vis)
            h_jr = build_vis_network_html(g_vis, cl_jr, f"Jaringan Ko-sitasi Jurnal (Top {topn}, min bobot {minw})", height=640)
            if h_jr:
                show_html(h_jr, 650)
            else:
                st.info("Tidak ada pasangan jurnal memenuhi ambang saat ini.")
        else:
            pos = nx.spring_layout(g, seed=11, k=1.1 / max(len(g) ** .5, 1), weight="weight")
            edges = go.Figure()
            for a, b, d in g.edges(data=True):
                edges.add_trace(go.Scatter(x=[pos[a][0], pos[b][0], None], y=[pos[a][1], pos[b][1], None], mode="lines",
                                           line=dict(width=0.5 + d["weight"] * 0.35, color="rgba(139,150,190,.35)"),
                                           hoverinfo="text", text=f"{cut(a, 30)} ↔ {cut(b, 30)}: {d['weight']}", showlegend=False))
            st_map = R.set_index("jurnal")["kekuatan"].to_dict()
            edges.add_trace(go.Scatter(
                x=[pos[k][0] for k in g], y=[pos[k][1] for k in g], mode="markers+text",
                text=[cut(k, 22) if st_map.get(k, 0) > R.head(topn)["kekuatan"].median() else "" for k in g],
                textposition="top center", textfont=dict(size=9, color="#dfe6f5"),
                hovertext=[f"{k}<br>kekuatan {st_map.get(k, 0)}" for k in g], hoverinfo="text",
                marker=dict(size=[10 + st_map.get(k, 0) ** .5 * 1.6 for k in g], color=[st_map.get(k, 0) for k in g],
                            colorscale=[[0, "#312e81"], [.5, "#8b5cf6"], [1, "#22d3ee"]], line=dict(width=0), opacity=.95),
                showlegend=False))
            edges.update_layout(xaxis=dict(visible=False), yaxis=dict(visible=False))
            st.plotly_chart(dark(edges, 640), **FIT)
        st.caption("Seret simpul, scroll zoom, cari jurnal, atau arahkan kursor untuk melihat kekuatan & klaster ko-sitasi.")
    with tab[2]:
        st.markdown("Pilih sebuah jurnal → lihat mitra ko-sitasi terkuatnya.")
        c = st.columns([3, 1])
        target = c[0].selectbox("Jurnal target", R["jurnal"].tolist())
        k = c[1].number_input("Jumlah mitra", 1, 10, 2)
        part = pd.DataFrame(PART.get(target, [])[:k], columns=["mitra_ko_sitasi", "ko_sitasi"])
        if len(part):
            cc = st.columns(min(len(part), 3))
            for i, r in part.head(3).iterrows():
                kpi(cc[i % len(cc)], f"Mitra #{i + 1}", cut(r["mitra_ko_sitasi"], 34), f"ko-sitasi {r['ko_sitasi']}×")
            st.write("")
            st.dataframe(part, hide_index=True, **FIT)
        else:
            st.info("Jurnal ini tidak punya mitra ko-sitasi.")
    with tab[3]:
        max_mp = max(int(P["kosita"].max()), 2) if len(P) else 2
        mp = st.slider("Ko-sitasi minimal", 1, min(max_mp, 20), min(5, max_mp))
        st.dataframe(P[P["kosita"] >= mp].rename(columns={"A": "jurnal_A", "B": "jurnal_B"}).head(500), hide_index=True, **FIT)


# ================================================================ PAPER–PAPER ====
elif page == PAGES[4]:
    st.markdown("## 🔗 Hubungan paper–paper (Sitasi Langsung & Kopling Bibliografis)")
    if REL.empty and PP.empty:
        st.warning("Belum ada data relasi paper–paper. Ambil referensi via OpenAlex di menu **📥 Input File Jurnal**.")
        st.stop()
    tabs = st.tabs(["Graf", "Tabel relasi", "Detail paper"])
    with tabs[0]:
        c = st.columns(3)
        for col, (lab, key) in zip(c, [("🔴 Sitasi langsung", "sitasi_langsung"), ("🔵 Bibliographic coupling", "bibliographic_coupling"),
                                       ("🟢 Ko-sitasi", "ko_sitasi")]):
            kpi(col, lab, int((REL["jenis_relasi"] == key).sum()) if len(REL) else 0)
        st.write("")
        h = html_gelap("graf_paper_paper.html")
        if h:
            show_html(h, 720)
        else:
            G_pp = build_graph_for_metrics("Kopling Bibliografis (Paper–Paper)", MENTAH, G, s_min=1)
            _, _, cl_pp = compute_network_metrics(G_pp)
            fig_pp = plot_network_plotly(G_pp, cl_pp, "cluster", height=620)
            if fig_pp:
                st.plotly_chart(fig_pp, **FIT)
            else:
                st.info("Tidak ada relasi paper–paper yang terbentuk pada dataset ini.")
        st.caption("Seret, zoom, arahkan kursor. **Coupling** = dua paper memakai referensi yang sama (tema riset terkini); "
                   "**ko-sitasi** = dua paper dikutip bersama oleh paper lain.")
    with tabs[1]:
        if len(REL):
            jenis = st.multiselect("Jenis relasi", REL["jenis_relasi"].unique().tolist(), REL["jenis_relasi"].unique().tolist())
            max_b = max(int(REL["bobot"].max()), 2)
            mb = st.slider("Bobot minimal (s)", 1, max_b, 1)
            st.dataframe(REL[REL["jenis_relasi"].isin(jenis) & (REL["bobot"] >= mb)][["jenis_relasi", "bobot", "judul_1", "judul_2"]],
                         hide_index=True, **FIT)
        else:
            st.info("Tidak ada baris relasi paper–paper.")
    with tabs[2]:
        if len(PP):
            title = st.selectbox("Pilih paper", PP.sort_values("jumlah_paper_terkait_(coupling)", ascending=False)["judul"].tolist())
            row = PP[PP["judul"] == title].iloc[0]
            c = st.columns(4)
            kpi(c[0], "Tahun", int(row["tahun"]) if row["tahun"] else "—")
            kpi(c[1], "Referensi", int(row["jumlah_referensi"]))
            kpi(c[2], "Paper terkait", int(row["jumlah_paper_terkait_(coupling)"]), "coupling")
            kpi(c[3], "Dikutip korpus", int(row["dikutip_paper_korpus_lain"]))
            key = row["paper"]
            rel = REL[(REL["paper_1"] == key) | (REL["paper_2"] == key)].copy() if len(REL) else pd.DataFrame()
            if len(rel):
                rel["paper_terkait"] = rel.apply(lambda r: r["judul_2"] if r["paper_1"] == key else r["judul_1"], axis=1)
                st.markdown("##### Paper terkait terkuat")
                st.dataframe(rel.sort_values("bobot", ascending=False)[["jenis_relasi", "bobot", "paper_terkait"]].head(15), hide_index=True, **FIT)
            refs = (MENTAH.get("papers", {}).get(key) or {}).get("refs", [])
            rr = pd.DataFrame([{"judul": (MENTAH.get("nodes", {}).get(r) or {}).get("title", r),
                                "tahun": (MENTAH.get("nodes", {}).get(r) or {}).get("year", ""),
                                "jurnal": (MENTAH.get("nodes", {}).get(r) or {}).get("venue", "")} for r in refs])
            st.markdown(f"##### Daftar referensi ({len(rr)})")
            st.dataframe(rr, hide_index=True, **FIT)


# ========================================================= REFERENSI & SITASI ====
elif page == PAGES[5]:
    st.markdown("## 🧬 Referensi & sitasi")
    refs = NODES[~NODES["di_korpus"]].copy() if len(NODES) and "di_korpus" in NODES.columns else pd.DataFrame()
    if refs.empty:
        st.warning("Belum ada data referensi. Ambil referensi via OpenAlex di menu **📥 Input File Jurnal**.")
        st.stop()
    tabs = st.tabs(["Paling sering dikutip", "Graf sitasi", "Graf ko-sitasi referensi", "Pasangan ko-sitasi"])
    with tabs[0]:
        max_n = max(min(len(refs), 30), 2)
        n = max_n if max_n <= 5 else st.slider("Top N", 5, max_n, min(15, max_n))
        v = refs.sort_values("dikutip_oleh_korpus", ascending=False).head(n).copy()
        v["label"] = v["judul"].map(lambda s: cut(s, 52)) + " (" + v["tahun"].astype(str) + ")"
        fig = px.bar(v[::-1], x="dikutip_oleh_korpus", y="label", orientation="h", color="dikutip_oleh_korpus",
                     color_continuous_scale=["#312e81", "#8b5cf6", "#f472b6"], hover_data={"jurnal": True, "label": False})
        fig.update_layout(coloraxis_showscale=False, yaxis_title=None, xaxis_title="Dikutip oleh N artikel korpus")
        st.plotly_chart(dark(fig, 110 + 30 * n), **FIT)
        yy = pd.to_numeric(refs[refs["dikutip_oleh_korpus"] >= 1]["tahun"], errors="coerce").dropna().astype(int)
        yc = yy[yy >= 2000].value_counts().sort_index().reset_index()
        yc.columns = ["tahun", "referensi"]
        if len(yc):
            st.plotly_chart(dark(px.area(yc, x="tahun", y="referensi", title="Distribusi tahun terbit referensi (≥2000)"), 300), **FIT)
    with tabs[1]:
        h = html_gelap("graf_sitasi.html")
        st.caption("🔴 artikel korpus · 🔵 referensi · ukuran = berapa kali dikutip korpus")
        if h:
            show_html(h, 720)
        else:
            st.info("Graf HTML statis tersedia untuk dataset bawaan. Untuk dataset unggahan, lihat jaringan ko-sitasi interaktif di tab **Graf ko-sitasi referensi** atau menu **📐 Metrik & Klaster**.")
    with tabs[2]:
        h = html_gelap("graf_kosita.html")
        st.caption("Warna = komunitas Louvain · garis tebal = sering dikutip bersama")
        if h:
            show_html(h, 720)
        else:
            G_co = build_graph_for_metrics("Ko-sitasi Referensi", MENTAH, G, k_min=2, w_min=2)
            _, _, cl_co = compute_network_metrics(G_co)
            fig_co = plot_network_plotly(G_co, cl_co, "cluster", height=620)
            if fig_co:
                st.plotly_chart(fig_co, **FIT)
            else:
                st.info("Belum ada pasangan referensi yang dikutip bersama ≥ 2 kali.")
    with tabs[3]:
        if len(KP):
            st.dataframe(KP[["jumlah_kosita", "judul_A", "judul_B", "dikutip_bersama_oleh"]].head(300), hide_index=True, **FIT)
        if len(K2):
            st.markdown("##### 2 mitra ko-sitasi terkuat per target")
            st.dataframe(K2, hide_index=True, **FIT)


# =========================================================== KO-KATA KUNCI (PPT) =
elif page == PAGES[6]:
    st.markdown("## 🏷️ Ko-kata kunci (Co-occurrence Keywords)")
    st.caption("Relasi 4 dari 5 (PPT Slide 8 & 19): dua kata kunci terhubung jika muncul di studi yang sama — "
               "mengungkap **struktur konseptual** dan **tren topik berdasarkan rata-rata tahun terbit**.")

    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.2, 1.2])
    src_mode = c1.selectbox("Sumber istilah", ["auto", "keywords", "text"],
                            format_func=lambda x: {"auto": "Otomatis (Keywords / Teks)",
                                                   "keywords": "Kolom Keywords",
                                                   "text": "Ekstraksi Judul & Abstrak"}[x])
    min_occ = c2.slider("Min. kemunculan kata kunci", 1, 15, 3, help="Ambang kemunculan sesuai PPT Slide 22 (umumnya 3–5).")
    min_co = c3.slider("Min. ko-kemunculan (edge)", 1, 10, 2)
    color_by = c4.radio("Warna simpul", ["Klaster Louvain", "Rata-rata Tahun"], horizontal=True)

    with st.expander("🔁 Penyatuan sinonim (Slide 19 — mis. CNN = Convolutional Neural Network)", expanded=False):
        syn_text = st.text_area("Format `varian = istilah_baku` (satu per baris):", value=DEFAULT_SYNONYMS, height=160)

    G_kw, df_kw, df_kw_pairs, mode_used = build_keyword_network(
        G, min_occ=min_occ, min_co=min_co, synonym_text=syn_text, source_mode=src_mode
    )
    summary_kw, df_kw_m, cl_kw = compute_network_metrics(G_kw)

    k = st.columns(4)
    kpi(k[0], "Sumber istilah", "Keywords" if "Keywords" in mode_used else "Judul+Abstrak", mode_used)
    kpi(k[1], "Kata kunci di graf", summary_kw["nodes"], f"ambang ≥ {min_occ} studi")
    kpi(k[2], "Relasi ko-kemunculan", summary_kw["edges"], f"bobot ≥ {min_co}")
    kpi(k[3], "Klaster Louvain", summary_kw["n_clusters"], f"modularity {summary_kw['modularity']:.3f}")
    st.write("")

    tabs = st.tabs(["🕸️ Graf Ko-kata Kunci", "📊 Frekuensi & Tren Tahun", "🔗 Pasangan Kata Kunci"])
    with tabs[0]:
        mode_kw = st.radio("Mode visualisasi graf", ["Interaktif (vis-network)", "Plotly"], horizontal=True, key="kw_vis_mode")
        if G_kw.number_of_nodes() == 0:
            st.info("Graf kosong pada ambang saat ini. Turunkan slider **Min. kemunculan** atau **Min. ko-kemunculan**.")
        elif mode_kw == "Interaktif (vis-network)":
            cm_kw = "year" if color_by == "Rata-rata Tahun" else "cluster"
            show_html(build_vis_network_html(G_kw, cl_kw, f"Graf Ko-kata Kunci ({mode_used})", color_mode=cm_kw, height=620), 630)
        else:
            fig_kw = plot_network_plotly(G_kw, cl_kw, "year" if color_by == "Rata-rata Tahun" else "cluster", height=620, label_top=28)
            if fig_kw:
                st.plotly_chart(fig_kw, **FIT)
        st.caption("Ukuran simpul = kekuatan keterhubungan (weighted degree); garis tebal = sering muncul bersamaan. "
                   "Ubah warna ke **Rata-rata Tahun** untuk melihat topik terbaru (overlay tren).")
    with tabs[1]:
        if len(df_kw):
            top_kw = df_kw.head(20).copy()
            fig_bar = px.bar(top_kw[::-1], x="frekuensi", y="kata_kunci", orientation="h",
                             color="rata_tahun" if top_kw["rata_tahun"].notna().any() else "frekuensi",
                             color_continuous_scale="Plasma", text="frekuensi",
                             hover_data={"rata_tahun": True})
            fig_bar.update_layout(yaxis_title=None, xaxis_title="Jumlah studi", coloraxis_colorbar_title="Rata tahun")
            st.plotly_chart(dark(fig_bar, 520), **FIT)
            st.dataframe(df_kw, hide_index=True, **FIT)
            st.download_button("⬇️ Unduh kata kunci (CSV)", df_kw.to_csv(index=False).encode("utf-8-sig"),
                               "kata_kunci.csv", "text/csv")
    with tabs[2]:
        if len(df_kw_pairs):
            st.dataframe(df_kw_pairs, hide_index=True, **FIT)
            st.download_button("⬇️ Unduh pasangan ko-kata kunci (CSV)", df_kw_pairs.to_csv(index=False).encode("utf-8-sig"),
                               "ko_kata_kunci.csv", "text/csv")
        else:
            st.info("Tidak ada pasangan kata kunci pada ambang saat ini.")


# ============================================================ KO-PENULISAN (PPT) =
elif page == PAGES[7]:
    st.markdown("## 👥 Ko-penulisan (Co-authorship)")
    st.caption("Relasi 5 dari 5 (PPT Slide 9 & 19): dua penulis terhubung jika menulis paper bersama — "
               "mengungkap **jaringan kolaborasi**, pusat riset, dan kelompok yang terisolasi.")

    c1, c2 = st.columns(2)
    min_p = c1.slider("Minimal jumlah paper penulis", 1, 5, 1)
    min_c = c2.slider("Minimal kolaborasi bersama (edge)", 1, 5, 1)

    G_au, df_au, df_au_pairs, multi_docs = build_coauthorship_network(G, min_papers=min_p, min_collab=min_c)
    sum_au, _, cl_au = compute_network_metrics(G_au)

    k = st.columns(4)
    kpi(k[0], "Penulis unik", len(df_au), "terdeteksi di korpus")
    kpi(k[1], "Paper multi-penulis", multi_docs, f"dari {len(G)} artikel")
    kpi(k[2], "Relasi kolaborasi", sum_au["edges"], f"bobot ≥ {min_c}")
    kpi(k[3], "Klaster kolaborasi", sum_au["n_clusters"], f"density {sum_au['density']:.4f}")
    st.write("")

    if multi_docs == 0:
        st.info("ℹ️ Dataset aktif hanya mencantumkan **1 penulis (penulis pertama)** per baris "
                "(keterbatasan bawaan Scopus Search API). Untuk melihat graf jejaring kolaborasi antar-penulis, "
                "unggah ekspor **CSV lengkap Scopus / RIS / BibTeX** di menu **📥 Input File Jurnal**.")

    tabs = st.tabs(["📊 Penulis Produktif", "🕸️ Graf Kolaborasi", "🔗 Pasangan Ko-penulisan"])
    with tabs[0]:
        if len(df_au):
            top_au = df_au.head(20)
            fig_au = px.bar(top_au[::-1], x="jumlah_paper", y="penulis", orientation="h", text="jumlah_paper",
                            color="jumlah_paper", color_continuous_scale=["#312e81", "#8b5cf6", "#22d3ee"])
            fig_au.update_layout(coloraxis_showscale=False, yaxis_title=None, xaxis_title="Jumlah artikel")
            st.plotly_chart(dark(fig_au, 480), **FIT)
            st.dataframe(df_au, hide_index=True, **FIT)
    with tabs[1]:
        if G_au.number_of_edges() > 0:
            mode_au = st.radio("Mode visualisasi graf", ["Interaktif (vis-network)", "Plotly"], horizontal=True, key="au_vis_mode")
            G_plot = G_au.subgraph([n for n in G_au.nodes() if G_au.degree(n) > 0]).copy()
            for n in G_plot.nodes():
                G_plot.nodes[n]["label"] = n
            if mode_au == "Interaktif (vis-network)":
                show_html(build_vis_network_html(G_plot, cl_au, "Graf Kolaborasi Ko-penulisan", height=600), 610)
            else:
                fig_g = plot_network_plotly(G_plot, cl_au, "cluster", height=600, label_top=25)
                st.plotly_chart(fig_g, **FIT)
        else:
            st.caption("Belum ada edge ko-penulisan pada ambang/dataset ini.")
    with tabs[2]:
        if len(df_au_pairs):
            st.dataframe(df_au_pairs, hide_index=True, **FIT)
        else:
            st.caption("Belum ada pasangan kolaborasi penulis yang tercatat.")


# ================================================== METRIK & KLASTER LOUVAIN =====
elif page == PAGES[8]:
    st.markdown("## 📐 Metrik Jaringan, Deteksi Klaster Louvain & Uji Sensitivitas Ambang")
    st.caption("Sesuai PPT Slide 20–22: evaluasi **Degree, Weighted Degree, Betweenness (karya jembatan), Modularity (> 0,3 = klaster jelas), Density**, "
               "uji ketahanan ambang (`k, w, s`), serta **penamaan tema klaster oleh peneliti**.")

    graph_type = st.selectbox(
        "Pilih jaringan yang dianalisis",
        ["Ko-sitasi Referensi", "Kopling Bibliografis (Paper–Paper)", "Ko-sitasi Jurnal", "Ko-kata Kunci"],
    )

    # Kontrol ambang sensitivitas (PPT Slide 22)
    sc = st.columns(4)
    k_min = sc[0].slider("Min. kutipan referensi (k)", 1, 10, 2, disabled=(graph_type != "Ko-sitasi Referensi"))
    w_min = sc[1].slider("Min. bobot ko-sitasi / ko-kata (w)", 1, 10, 2, disabled=(graph_type == "Kopling Bibliografis (Paper–Paper)"))
    s_min = sc[2].slider("Min. referensi bersama (s)", 1, 10, 2, disabled=(graph_type != "Kopling Bibliografis (Paper–Paper)"))
    kw_min = sc[3].slider("Min. kemunculan kata kunci", 1, 10, 3, disabled=(graph_type != "Ko-kata Kunci"))

    ex_v = []
    if graph_type == "Ko-sitasi Jurnal" and len(JR):
        ex_v = st.multiselect("Kecualikan venue (mis. arXiv)", sorted(JR["jurnal"].tolist()), default=[])

    # Simpan ambang terakhir ke session_state untuk generator paragraf Metode (Slide 24)
    st.session_state["last_thresholds"] = {"k": k_min, "w": w_min, "s": s_min, "kw": kw_min, "graph": graph_type}

    G_m = build_graph_for_metrics(graph_type, MENTAH, G, k_min=k_min, w_min=w_min, s_min=s_min, kw_min=kw_min, exclude_venues=tuple(ex_v))
    summary, df_m, cl_map = compute_network_metrics(G_m)
    st.session_state["last_metrics"] = summary

    # KPI Global (PPT Slide 20)
    mod_status = "✅ Struktur klaster jelas (> 0,30)" if summary["modularity"] > 0.30 else "⚠️ Klaster lemah / saling tumpang tindih (≤ 0,30)"
    c = st.columns(5)
    kpi(c[0], "Node (simpul)", f"{summary['nodes']:,}", graph_type)
    kpi(c[1], "Edge (garis)", f"{summary['edges']:,}", "relasi berbobot")
    kpi(c[2], "Density", f"{summary['density']:.4f}", "kepadatan graf (0–1)")
    kpi(c[3], "Klaster Louvain", summary["n_clusters"], "deteksi otomatis")
    kpi(c[4], "Modularity", f"{summary['modularity']:.3f}", mod_status)
    st.write("")

    if summary["nodes"] == 0:
        st.warning("Tidak ada node yang lolos ambang saat ini. Coba turunkan nilai slider ambang di atas.")
        st.stop()

    tabs = st.tabs([
        "🕸️ Graf Klaster Louvain",
        "📊 Metrik Node & Jembatan",
        "🏷️ Penamaan Klaster (Slide 21)",
        "🧪 Uji Sensitivitas Ambang & Ekspor (Slide 22–23)",
    ])

    with tabs[0]:
        mode_mk = st.radio("Mode visualisasi graf", ["Interaktif (vis-network)", "Plotly"], horizontal=True, key="mk_vis_mode")
        if mode_mk == "Interaktif (vis-network)":
            show_html(build_vis_network_html(G_m, cl_map, f"Klaster Louvain · {graph_type}", height=620), 630)
        else:
            fig_m = plot_network_plotly(G_m, cl_map, "cluster", height=620, label_top=22)
            if fig_m:
                st.plotly_chart(fig_m, **FIT)
        st.caption("Warna simpul = klaster Louvain; ukuran = weighted degree. Ubah slider ambang untuk menguji ketahanan klaster (Slide 22).")

    with tabs[1]:
        # Sorot 3 node jembatan antar-klaster (Betweenness tertinggi — Slide 20 & 21)
        bridges = df_m.sort_values("betweenness", ascending=False).head(3)
        st.markdown("#### 🌉 Karya / Node Jembatan Antar-Klaster (Betweenness Centrality Tertinggi)")
        bc = st.columns(min(len(bridges), 3))
        for idx_b, (_, br) in enumerate(bridges.iterrows()):
            kpi(bc[idx_b], f"Jembatan #{idx_b + 1} · Klaster {int(br['klaster'])}",
                cut(br["label"], 36), f"betweenness {br['betweenness']:.4f} · degree {int(br['degree'])}")
        st.write("")
        st.markdown("#### Tabel lengkap metrik jaringan per node")
        st.dataframe(
            df_m[["klaster", "label", "degree", "weighted_degree", "betweenness", "pagerank", "frekuensi", "tahun"]],
            hide_index=True, **FIT,
        )
        st.download_button("⬇️ Unduh Metrik Node (CSV)", df_m.to_csv(index=False).encode("utf-8-sig"),
                           "metrik_jaringan.csv", "text/csv")

    with tabs[2]:
        st.markdown("#### Penamaan Klaster (PPT Slide 21: *Algoritma memberi nomor, peneliti memberi nama*)")
        st.caption("Baca 5–10 anggota teratas di tiap klaster (urut weighted degree tertinggi), cari benang merah objek/metode/konteks, lalu beri nama tema klaster.")
        cluster_names = st.session_state.setdefault("cluster_names", {})
        export_rows = []
        for cid in sorted(df_m["klaster"].unique()):
            sub = df_m[df_m["klaster"] == cid].sort_values("weighted_degree", ascending=False)
            top_bridge = sub.sort_values("betweenness", ascending=False).iloc[0]
            key_name = f"{graph_type}::C{cid}"
            default_nm = cluster_names.get(key_name, f"Tema Klaster {cid}")
            with st.expander(f"Klaster #{cid} · {len(sub)} anggota · Jembatan utama: {cut(top_bridge['label'], 55)}", expanded=(cid <= 3)):
                nm = st.text_input(f"Nama tema untuk Klaster #{cid}", value=default_nm, key=f"cname_{key_name}")
                cluster_names[key_name] = nm
                st.dataframe(sub[["label", "tahun", "weighted_degree", "betweenness", "degree"]].head(10),
                             hide_index=True, **FIT)
            for _, row_c in sub.iterrows():
                export_rows.append({
                    "klaster_id": cid, "nama_tema_klaster": nm, "label": row_c["label"],
                    "tahun": row_c["tahun"], "degree": row_c["degree"],
                    "weighted_degree": row_c["weighted_degree"], "betweenness": row_c["betweenness"],
                })
        df_cl_exp = pd.DataFrame(export_rows)
        st.download_button("⬇️ Unduh Tabel Klaster Bernama (CSV)", df_cl_exp.to_csv(index=False).encode("utf-8-sig"),
                           "tabel_klaster_louvain.csv", "text/csv")

    with tabs[3]:
        st.markdown("#### 🧪 Uji Sensitivitas Multi-Ambang Otomatis (PPT Slide 22)")
        st.caption("Membandingkan perubahan jumlah node, edge, density, klaster Louvain, dan modularity pada beberapa variasi ambang.")
        param_nm, df_sens = sensitivity_table(graph_type, MENTAH, G, exclude_venues=tuple(ex_v))
        st.markdown(f"**Parameter diuji:** `{param_nm}`")
        if len(df_sens):
            st.dataframe(df_sens, hide_index=True, **FIT)
            fig_s = go.Figure()
            fig_s.add_trace(go.Scatter(x=df_sens["Ambang"], y=df_sens["Modularity"], mode="lines+markers+text",
                                       name="Modularity", text=[f"{v:.3f}" for v in df_sens["Modularity"]],
                                       textposition="top center", line=dict(color="#22d3ee", width=3)))
            fig_s.add_hline(y=0.30, line_dash="dash", line_color="#fbbf24", annotation_text="Batas klaster jelas (0.30)")
            fig_s.update_layout(yaxis_title="Modularity", xaxis_title="Variasi Ambang")
            st.plotly_chart(dark(fig_s, 330), **FIT)
        st.markdown("#### 💾 Ekspor Graf Terfilter untuk Gephi / VOSviewer (PPT Slide 23)")
        ex1, ex2 = st.columns(2)
        ex1.download_button("⬇️ Unduh Graf Aktif (.gexf)", export_graph_bytes(G_m, "gexf"),
                            "graf_bibliometrik_terfilter.gexf", "application/xml", **FIT)
        ex2.download_button("⬇️ Unduh Graf Aktif (.graphml)", export_graph_bytes(G_m, "graphml"),
                            "graf_bibliometrik_terfilter.graphml", "application/xml", **FIT)


# ============================================================== UNDUH PDF & GAGAL ===
elif page == PAGES[9]:
    st.markdown("## 📄 Unduh PDF Artikel, Laporan Analisis (PDF) & Status Gagal")

    pdf_dir = DATA / "pdf_slr"
    if not IS_CUSTOM and pdf_dir.exists():
        if len(UL) and "file" in UL.columns:
            ok_files = [str(f).strip() for f in UL[UL["status"] == "berhasil"]["file"].dropna() if str(f).strip()]
            local_pdfs = [pdf_dir / fn for fn in ok_files if (pdf_dir / fn).exists()]
        else:
            local_pdfs = sorted(pdf_dir.glob("*.pdf"))
    else:
        local_pdfs = []

    if len(UL):
        ok = int((UL["status"] == "berhasil").sum())
        c = st.columns(4)
        kpi(c[0], "Laporan dicari", len(UL), "reports sought")
        kpi(c[1], "PDF diperoleh", ok, f"{ok / max(len(UL), 1):.0%} open access")
        kpi(c[2], "PDF siap unduh lokal", len(local_pdfs), "di folder pdf_slr/")
        kpi(c[3], "Tidak diperoleh", len(UL) - ok, "reports not retrieved")
        st.write("")

    t_dl, t_rep, t_fail = st.tabs(["✅ Unduh PDF Artikel", "📑 Ekspor Laporan Analisis (PDF)", "❌ Statistik & Referensi Gagal"])

    # ---- Tab 1: Unduh PDF Lokal + Cari PDF Open Access ----
    with t_dl:
        if local_pdfs:
            st.markdown(f"#### 📂 Daftar PDF Tersedia ({len(local_pdfs)} file)")
            c_top1, c_top2 = st.columns([2.2, 1])
            q_pdf = c_top1.text_input("🔍 Cari judul / nama file PDF", key="q_pdf_local")
            c_top2.write("")
            c_top2.download_button(
                f"📦 Unduh Semua PDF ({len(local_pdfs)} file .zip)",
                build_pdf_zip(local_pdfs),
                "kumpulan_pdf_slr.zip",
                "application/zip",
                **FIT,
            )

            # Petakan nama file -> judul, tahun, jalur dari log_unduh.csv
            meta_by_file = {}
            if len(UL) and "file" in UL.columns:
                for _, row_u in UL[UL["status"] == "berhasil"].iterrows():
                    fn = str(row_u.get("file", "") or "").strip()
                    if fn:
                        meta_by_file[fn] = row_u

            shown = 0
            for p_file in local_pdfs:
                row_u = meta_by_file.get(p_file.name)
                title_p = str(row_u["title"]) if row_u is not None else p_file.stem
                yr_p = str(row_u["year"]) if row_u is not None else ""
                jal_p = str(row_u["jalur"]) if row_u is not None else "Lokal"
                size_mb = p_file.stat().st_size / (1024 * 1024)
                if q_pdf and (q_pdf.lower() not in title_p.lower() and q_pdf.lower() not in p_file.name.lower()):
                    continue
                shown += 1
                col_info, col_btn = st.columns([4, 1.3], vertical_alignment="center")
                col_info.markdown(f"**{shown}. {title_p}**  \n"
                                  f"<small style='color:#8c98bd'>{yr_p} · {jal_p} · `{p_file.name}` ({size_mb:.2f} MB)</small>",
                                  unsafe_allow_html=True)
                col_btn.download_button(
                    "⬇️ Unduh PDF",
                    p_file.read_bytes(),
                    p_file.name,
                    "application/pdf",
                    key=f"dl_pdf_{p_file.name}",
                    **FIT,
                )
            if shown == 0:
                st.caption("Tidak ada PDF yang cocok dengan pencarian.")
        else:
            st.info("Belum ada file PDF lokal untuk dataset ini. Gunakan fitur pencarian **Open Access PDF** di bawah berdasarkan DOI.")

        st.divider()
        st.markdown("#### 🌐 Cari & Unduh PDF Open Access Otomatis (Unpaywall / OpenAlex)")
        st.caption("Berlaku untuk seluruh artikel di korpus (termasuk file CSV/RIS/BibTeX yang baru Anda unggah) yang memiliki DOI.")
        df_doi = G[G["doi"].fillna("").astype(str).str.strip() != ""].copy() if "doi" in G.columns else pd.DataFrame()
        if len(df_doi):
            pick_oa = st.selectbox("Pilih artikel ber-DOI:", df_doi["title"].tolist(), key="pick_oa_pdf")
            row_oa = df_doi[df_doi["title"] == pick_oa].iloc[0]
            doi_oa = norm_doi(row_oa["doi"])
            st.caption(f"DOI: `https://doi.org/{doi_oa}`")
            if st.button("🔎 Cari & Ambil PDF Open Access", type="primary"):
                with st.spinner("Mencari PDF legal Open Access di Unpaywall & OpenAlex…"):
                    pdf_bytes, oa_url, oa_src, err_msg = find_open_access_pdf(doi_oa)
                st.session_state["oa_pdf_result"] = {
                    "title": pick_oa, "doi": doi_oa, "bytes": pdf_bytes,
                    "url": oa_url, "src": oa_src, "err": err_msg,
                }
            oa_res = st.session_state.get("oa_pdf_result")
            if oa_res and oa_res["doi"] == doi_oa:
                if oa_res["bytes"]:
                    safe_fn = re.sub(r"[^a-zA-Z0-9._-]+", "_", doi_oa) + ".pdf"
                    st.success(f"PDF ditemukan melalui **{oa_res['src']}** ({len(oa_res['bytes']) / 1024:.0f} KB).")
                    st.download_button(f"⬇️ Simpan {safe_fn}", oa_res["bytes"], safe_fn, "application/pdf")
                else:
                    st.warning(oa_res["err"])
                    if oa_res["url"]:
                        st.markdown(f"🔗 Buka tautan langsung di browser: [{oa_res['url']}]({oa_res['url']})")
        else:
            st.caption("Tidak ada artikel dengan kolom DOI pada dataset aktif.")

    # ---- Tab 2: Ekspor Laporan Ringkasan Analisis ke PDF ----
    with t_rep:
        st.markdown("#### 📑 Ekspor Laporan Ringkasan Analisis Bibliometrik (PDF)")
        st.caption("Menghasilkan dokumen PDF 2 halaman berisi KPI korpus, grafik tren tahun, Top 8 sumber terbit, "
                   "Top 8 referensi paling dikutip, Top 8 jurnal ko-sitasi, dan paragraf metode.")
        label_ds = custom_ds["filename"] if IS_CUSTOM else "SLR Multi-label Cyberbullying, Hate Speech & Sarcasm (63 artikel)"
        th_r = st.session_state.get("last_thresholds", {"k": 2, "w": 2, "s": 2, "kw": 3})
        lm_r = st.session_state.get("last_metrics", {})
        n_ref_r = int((~NODES["di_korpus"]).sum()) if len(NODES) and "di_korpus" in NODES.columns else 0
        paragraf_r = (
            f"Metadata dan daftar referensi diambil dari {label_ds} ({len(G)} artikel unik, {n_ref_r:,} referensi unik). "
            f"Analisis mencakup statistik deskriptif, ko-sitasi (k >= {th_r['k']}, w >= {th_r['w']}), kopling bibliografis "
            f"(s >= {th_r['s']}), ko-kata kunci (kemunculan >= {th_r['kw']}), ko-penulisan, serta klaster Louvain (NetworkX)."
        )
        if st.button("📄 Buat Laporan PDF Sekarang", type="primary"):
            with st.spinner("Menyusun laporan PDF…"):
                rep_bytes = generate_analysis_pdf_report(label_ds, G, NODES, JR, lm_r, paragraf_r)
            st.session_state["report_pdf_bytes"] = rep_bytes
        if st.session_state.get("report_pdf_bytes"):
            st.success("Laporan PDF siap diunduh!")
            st.download_button(
                "⬇️ Unduh Laporan_Analisis_SLR.pdf",
                st.session_state["report_pdf_bytes"],
                "Laporan_Analisis_SLR.pdf",
                "application/pdf",
            )

    # ---- Tab 3: Statistik & Referensi Gagal ----
    with t_fail:
        if UL.empty or GAGAL.empty:
            st.info("Statistik & daftar referensi gagal (`pdf_slr/log_unduh.csv`) hanya tersedia pada dataset bawaan SLR.")
        else:
            def kategori(s):
                s = str(s)
                if "Tidak ada DOI" in s:
                    return "Tanpa DOI"
                if "OA tetapi" in s:
                    return "Open access, unduh otomatis diblokir (coba manual)"
                if "Elsevier: akses ditolak" in s:
                    return "Elsevier tanpa akses institusi"
                if "tidak open access" in s:
                    return "Berbayar (paywall)"
                return "Lainnya"
            GG = GAGAL.copy()
            GG["kategori"] = GG["alasan_gagal"].map(kategori)
            a, b = st.columns([1, 1.2])
            a.plotly_chart(dark(px.pie(GG, names="kategori", hole=.62, title="Penyebab gagal"), 340), **FIT)
            jal = UL[UL["status"] == "berhasil"]["jalur"].value_counts().reset_index()
            jal.columns = ["jalur", "pdf"]
            b.plotly_chart(dark(px.bar(jal, x="jalur", y="pdf", text="pdf", title="PDF berhasil per jalur"), 340), **FIT)
            st.markdown("#### ❌ Daftar referensi yang PDF-nya tidak dapat diunduh")
            kat = st.multiselect("Filter kategori", sorted(GG["kategori"].unique()), sorted(GG["kategori"].unique()))
            v = GG[GG["kategori"].isin(kat)]
            st.dataframe(v[["no", "referensi", "kategori", "link"]], hide_index=True,
                         column_config={"link": st.column_config.LinkColumn("Buka DOI", display_text="buka"),
                                        "referensi": st.column_config.TextColumn("Referensi", width="large")}, **FIT)
            d = st.columns(2)
            d[0].download_button("⬇️ Daftar gagal (CSV)", GAGAL.to_csv(index=False).encode("utf-8-sig"), "daftar_referensi_gagal.csv", "text/csv")
            t = DATA / "pdf_slr" / "daftar_referensi_gagal.txt"
            if t.exists():
                d[1].download_button("⬇️ Daftar gagal (TXT)", t.read_bytes(), "daftar_referensi_gagal.txt")


# ========================================================= METODE & PELAPORAN ====
else:
    st.markdown("## ℹ️ Metode, Pelaporan Naskah & Daftar Periksa")
    q = DATA / "hasil_slr" / "kueri_dipakai.json"
    kj = json.loads(q.read_text(encoding="utf-8")) if (not IS_CUSTOM and q.exists()) else {}
    st.markdown('<div class="card"><b>Alur 6 Tahap (PPT Slide 10):</b> ① Perumusan kueri → ② Pencarian (Scopus / unggah CSV/RIS/BibTeX) → '
                '③ Penggabungan & hapus duplikat (DOI + judul) → ④ Pelengkapan metadata (OpenAlex, Semantic Scholar) → '
                '⑤ Penyaringan PRISMA → ⑥ Ekstraksi referensi & analisis 5 relasi graf + metrik Louvain.</div>', unsafe_allow_html=True)

    if kj:
        st.markdown("#### Kueri Scopus")
        st.code(kj.get("scopus", "—"), language="text")

    # Generator Paragraf Metode otomatis (PPT Slide 24)
    st.markdown("#### ✍️ Contoh Paragraf Metode Siap Salin (PPT Slide 24)")
    th = st.session_state.get("last_thresholds", {"k": 2, "w": 2, "s": 2, "kw": 3})
    lm = st.session_state.get("last_metrics", {})
    n_ref_tot = int((~NODES["di_korpus"]).sum()) if len(NODES) and "di_korpus" in NODES.columns else 0
    sumber_txt = custom_ds["filename"] if IS_CUSTOM else "Scopus, OpenAlex, dan Crossref"
    mod_txt = f" (menghasilkan {lm['n_clusters']} klaster dengan modularity {lm['modularity']:.3f})" if lm else ""
    paragraf = (
        f"Metadata dan daftar referensi diambil dari {sumber_txt} dengan total {len(G)} artikel unik "
        f"dan {n_ref_tot:,} referensi unik setelah penghapusan duplikat berdasarkan DOI dan judul yang dinormalisasi. "
        f"Analisis mencakup statistik deskriptif, ko-sitasi (referensi dikutip ≥ {th['k']} studi, bobot ko-sitasi ≥ {th['w']}), "
        f"kopling bibliografis (berbagi ≥ {th['s']} referensi), ko-kemunculan kata kunci (kemunculan ≥ {th['kw']} studi), "
        f"serta ko-penulisan. Jaringan dibangun dengan Python (NetworkX); klaster diidentifikasi dengan algoritma Louvain "
        f"(Blondel dkk., 2008){mod_txt} dan diberi nama berdasarkan anggota yang paling berpengaruh serta node jembatan "
        f"dengan betweenness centrality tertinggi."
    )
    st.code(paragraf, language="text")

    st.markdown("#### 📖 Istilah & Metrik (PPT Slide 4 & 20)")
    st.markdown("""
- **Sitasi langsung**: paper A mengutip referensi R (mengungkap karya paling berpengaruh).
- **Ko-sitasi**: dua referensi/jurnal dikutip **bersama** oleh paper yang sama (fondasi intelektual / masa lalu).
- **Kopling bibliografis**: dua paper dalam korpus mengutip referensi yang sama (tema riset terkini / masa kini).
- **Ko-kata kunci**: dua istilah muncul pada studi yang sama (struktur konseptual & tren rata-rata tahun).
- **Ko-penulisan**: dua penulis menerbitkan artikel bersama (jaringan kolaborasi).
- **Degree / Weighted degree**: jumlah tetangga langsung / jumlah bobot seluruh edge.
- **Betweenness centrality**: seberapa sering node berada di jalur terpendek antar-node lain (*karya jembatan antar-klaster*).
- **Modularity (0–1)**: kejelasan pembagian klaster (> 0,30 menandakan struktur klaster jelas).
- **Density**: proporsi edge yang ada dibandingkan seluruh kemungkinan edge.
""")

    st.markdown("#### ⚠️ Enam Keterbatasan yang Perlu Dilaporkan (PPT Slide 25)")
    st.markdown(f"""
1. **Cakupan database**: graf hanya mencerminkan literatur yang terindeks pada sumber yang dipakai (korpus saat ini: {len(G)} artikel).
2. **Kelengkapan referensi**: sumber terbuka (OpenAlex/Crossref) bergantung pada penerbit yang membagikan daftar pustaka; sebagian artikel tanpa DOI/referensi.
3. **Kualitas data**: variasi nama penulis, kata kunci, dan nama jurnal/konferensi perlu dinormalisasi & disatukan sinonimnya.
4. **Bias usia sitasi**: karya lama berpeluang lebih banyak dikutip; karya terbaru yang penting bisa belum terlihat menonjol.
5. **Sensitivitas ambang**: struktur klaster dapat berubah ketika ambang `k, w, s` diubah — laporkan nilai ambang dan uji ketahanannya di menu **📐 Metrik & Klaster**.
6. **Bukan pengganti membaca**: klaster graf menunjukkan keterkaitan bibliometrik, bukan penilaian kualitas metodologi atau isi temuan studi.
""")

    st.markdown("#### ✅ Daftar Periksa Sebelum Naskah Dikirim (PPT Slide 26)")
    checklist_items = [
        "Kueri, database, dan tanggal pencarian terdokumentasi",
        "Duplikat dihapus dan dicatat di flow diagram PRISMA",
        "Cakupan analisis ditentukan: semua hasil atau studi terinklusi",
        "Kelengkapan daftar referensi diperiksa per studi",
        "Kata kunci dan nama penulis sudah dibersihkan / disatukan sinonimnya",
        "Ambang (k, w, s) dipilih, dilaporkan, dan diuji ketahanannya",
        "Setiap klaster Louvain sudah diberi nama berdasarkan anggotanya",
        "Temuan graf dikaitkan dengan sintesis SLR di bagian Diskusi",
        "Hasil snowballing disaring dan masuk jalur 'metode lain' PRISMA",
        "Enam keterbatasan analisis bibliometrik sudah dilaporkan di naskah",
    ]
    c_l, c_r = st.columns(2)
    checked = 0
    for idx_c, item in enumerate(checklist_items):
        col_t = c_l if idx_c < 5 else c_r
        if col_t.checkbox(item, key=f"chk_slr_{idx_c}"):
            checked += 1
    st.progress(checked / len(checklist_items), text=f"Kelengkapan pelaporan: {checked}/{len(checklist_items)} butir selesai")

    if not IS_CUSTOM:
        st.markdown("#### Unduh graf lengkap")
        c = st.columns(3)
        for col, f in zip(c, ["graf_sitasi.gexf", "graf_sitasi.graphml", "ringkasan_graf.txt"]):
            p = DATA / "hasil_graf" / f
            if p.exists():
                col.download_button(f"⬇️ {f}", p.read_bytes(), f)
