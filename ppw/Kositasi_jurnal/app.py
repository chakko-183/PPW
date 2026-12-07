# =============================================================================
# SLR Studio — Dasbor hasil SLR (tema gelap)
# Topik : Klasifikasi multi-label cyberbullying, ujaran kebencian & sarkasme (IndoBERT + BiLSTM/leksikal)
# Isi   : korpus Scopus, referensi & graf sitasi, ko-sitasi jurnal, relasi paper-paper, status PDF
# Data  : folder data/ (hasil dari slr_fetch.py, unduh_pdf.py, referensi_graf.py)
# =============================================================================
import inspect
import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
# fallback: bila hasil_slr/ hasil_graf/ pdf_slr/ ada langsung di folder app (tanpa subfolder data/)
if not (DATA / "hasil_slr").exists() and (BASE / "hasil_slr").exists():
    DATA = BASE
st.set_page_config(page_title="SLR Studio · Ko-sitasi Jurnal", page_icon="🕸️", layout="wide",
                   initial_sidebar_state="expanded")

FIT = {"width": "stretch"} if "width" in inspect.signature(st.dataframe).parameters \
    else {"use_container_width": True}
ACC = ["#8b5cf6", "#22d3ee", "#f472b6", "#34d399", "#fbbf24", "#60a5fa", "#fb7185"]

st.markdown("""
<style>
#MainMenu, footer {visibility:hidden}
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
.stDownloadButton>button, .stButton>button {border-radius:12px; border:1px solid #3d3194; font-weight:600;
          background:linear-gradient(135deg,#8b5cf6,#4f46e5); color:#fff}
.stDownloadButton>button:hover, .stButton>button:hover {filter:brightness(1.12); border-color:#a78bfa}
button[data-baseweb="tab"] {font-weight:600}
div[data-testid="stSidebar"] div[role="radiogroup"] label {padding:8px 10px; border-radius:10px}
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
def _mentah(path, stamp):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"papers": {}, "nodes": {}}


def mentah():
    p = DATA / "hasil_graf" / "referensi_mentah.json"
    return _mentah(str(p), _stamp(p))


def html_gelap(name):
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


@st.cache_data(show_spinner=False)
def jurnal_kosita(exclude=(), stamp=0):
    """Ko-sitasi level jurnal dari referensi_mentah.json. exclude = nama venue yang dibuang (mis. arXiv)."""
    D = mentah()
    papers, nodes = D["papers"], D["nodes"]
    ex = {vnorm(e) for e in exclude}
    disp, pair, cnt = {}, Counter(), Counter()
    for c, p in papers.items():
        vs = set()
        for r in p["refs"]:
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

PAGES = ["🏠 Beranda", "📚 Korpus", "🏆 Ko-sitasi Jurnal", "🔗 Paper–Paper", "🧬 Referensi & Sitasi",
         "📄 PDF & Gagal", "ℹ️ Metode"]
with st.sidebar:
    st.markdown("### 🕸️ SLR Studio")
    st.caption("Multi-label · Cyberbullying · Hate speech · Sarcasm")
    page = st.radio("Menu", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    st.caption(f"Korpus **{len(G)}** artikel · **{len(NODES) - len(G) if len(NODES) else 0}** referensi unik")
    st.caption("Data: Scopus · OpenAlex · Unpaywall")

if G.empty:
    st.error("Data tidak ditemukan.")
    st.markdown(f"App mencari: `{DATA / 'hasil_slr' / 'hasil_gabungan.csv'}`")
    st.markdown("Isi folder app: " + ", ".join(f"`{x.name}`" for x in sorted(BASE.iterdir())[:30]))
    st.info("Yang harus ada: `hasil_slr/hasil_gabungan.csv`, `hasil_graf/…`, `pdf_slr/…` — "
            "di samping `app.py` atau di dalam `data/`. Setelah memindahkan file, hentikan server (Ctrl+C), "
            "jalankan ulang, atau tekan **C → Clear cache** di app.")
    st.stop()

# ================================================================== BERANDA ======
if page == PAGES[0]:
    st.markdown("""<div class="hero"><h1>Peta Ko-sitasi Jurnal</h1>
    <p>Systematic literature review klasifikasi <b>multi-label</b> untuk mendeteksi cyberbullying, ujaran kebencian,
    dan sarkasme pada komentar TikTok/X dengan metode <b>hybrid</b> (IndoBERT + BiLSTM / fitur leksikal):
    korpus, referensi, graf sitasi, dan jurnal dengan ko-sitasi tertinggi.</p></div>""", unsafe_allow_html=True)
    n_ref = int((~NODES["di_korpus"]).sum()) if len(NODES) else 0
    ok = int((UL["status"] == "berhasil").sum()) if len(UL) else 0
    c = st.columns(5)
    kpi(c[0], "Artikel korpus", len(G), "Scopus 2016–2026")
    kpi(c[1], "Referensi unik", f"{n_ref:,}", f"{int(len(REL))} relasi paper–paper")
    kpi(c[2], "Jurnal di referensi", f"{len(JR):,}", "dihitung ko-sitasinya")
    kpi(c[3], "PDF diperoleh", f"{ok}/{len(UL)}", f"{ok / max(len(UL), 1):.0%} legal / open access")
    kpi(c[4], "Punya abstrak", f"{G['abstract'].notna().mean():.0%}", "OpenAlex / S2")
    st.write("")
    a, b = st.columns([1.05, 1])
    with a:
        ident = int(LOG[LOG["database"] != "Gabungan"]["jumlah_hasil"].sum()) if len(LOG) else len(G)
        st.markdown("#### Alur PRISMA")
        fig = go.Figure(go.Funnel(y=["Teridentifikasi (Scopus)", "Setelah hapus duplikat", "Laporan dicari", "Laporan diperoleh (PDF)"],
                                  x=[ident, len(G), len(UL), ok], textinfo="value+percent initial",
                                  marker=dict(color=ACC[:4])))
        st.plotly_chart(dark(fig, 330), **FIT)
    with b:
        st.markdown("#### Artikel per tahun")
        yc = G["year"].dropna().astype(int).value_counts().sort_index().reset_index()
        yc.columns = ["tahun", "artikel"]
        st.plotly_chart(dark(px.bar(yc, x="tahun", y="artikel", text="artikel"), 330), **FIT)
    st.markdown("#### Temuan utama")
    top = JR.iloc[0] if len(JR) else None
    refs = NODES[~NODES["di_korpus"]].sort_values("dikutip_oleh_korpus", ascending=False).head(3) if len(NODES) else pd.DataFrame()
    if top is not None:
        st.markdown(f'<div class="finding">🏆 Jurnal dengan ko-sitasi tertinggi: <b>{top["jurnal"]}</b> '
                    f'(kekuatan {int(top["total_kekuatan_kosita"])}, {int(top["jumlah_jurnal_mitra"])} jurnal mitra). '
                    f'Catatan: arXiv adalah server preprint — kecualikan di tab Ko-sitasi Jurnal bila ingin hanya jurnal/konferensi.</div>',
                    unsafe_allow_html=True)
    for _, r in refs.iterrows():
        st.markdown(f'<div class="finding">📌 <b>{cut(r["judul"], 90)}</b> ({r["tahun"]}) — dikutip '
                    f'<b>{int(r["dikutip_oleh_korpus"])}×</b> oleh korpus</div>', unsafe_allow_html=True)

# =================================================================== KORPUS ======
elif page == PAGES[1]:
    st.markdown("## 📚 Korpus artikel")
    c = st.columns([2, 1, 1])
    q = c[0].text_input("🔍 Cari judul / abstrak")
    yr = c[1].slider("Tahun", int(G.year.min()), int(G.year.max()), (int(G.year.min()), int(G.year.max())))
    jr = c[2].multiselect("Jurnal", sorted(G["journal"].dropna().unique()))
    v = G[(G.year >= yr[0]) & (G.year <= yr[1])]
    if q:
        v = v[v["title"].fillna("").str.contains(q, case=False) | v["abstract"].fillna("").str.contains(q, case=False)]
    if jr:
        v = v[v["journal"].isin(jr)]
    st.caption(f"{len(v)} dari {len(G)} artikel")
    t = v.assign(DOI=v["doi"].map(doi_link))[["year", "title", "journal", "authors", "DOI"]]
    st.dataframe(t, hide_index=True, column_config={"DOI": st.column_config.LinkColumn("DOI", display_text=r"https://doi\.org/(.*)")}, **FIT)
    st.download_button("⬇️ CSV (terfilter)", v.to_csv(index=False).encode("utf-8-sig"), "korpus.csv", "text/csv")
    if len(v):
        st.markdown("#### Baca abstrak")
        pick = st.selectbox("Artikel", v["title"].tolist())
        r = v[v["title"] == pick].iloc[0]
        st.markdown(f'<div class="card"><b>{r["title"]}</b><br><span style="color:#8c98bd">{r["authors"]} · {r["journal"]} · {int(r["year"])}</span>'
                    f'<br><br>{r["abstract"] if isinstance(r["abstract"], str) else "<i>Abstrak tidak tersedia.</i>"}</div>',
                    unsafe_allow_html=True)

# ============================================================= KO-SITASI JURNAL ==
elif page == PAGES[2]:
    st.markdown("## 🏆 Ko-sitasi jurnal")
    st.caption("Dua jurnal **ko-sitasi** bila dikutip bersama oleh artikel korpus yang sama. "
               "Kekuatan jurnal = jumlah artikel korpus yang mengutipnya bersama jurnal lain, dijumlah ke semua mitra.")
    allv = sorted(JR["jurnal"].tolist())
    ex = st.multiselect("Kecualikan venue (mis. preprint)", allv, default=[],
                        help="💡 arXiv = server preprint, bukan jurnal. Coba kecualikan untuk peringkat 'jurnal sungguhan'.")
    R, P, PART = jurnal_kosita(tuple(ex), _stamp(DATA / 'hasil_graf' / 'referensi_mentah.json'))
    tab = st.tabs(["Peringkat", "Jaringan jurnal", "2 mitra ko-sitasi", "Pasangan teratas"])
    with tab[0]:
        n = st.slider("Tampilkan N jurnal", 5, 40, 15)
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
        c = st.columns(2)
        topn = c[0].slider("Jumlah jurnal pada graf", 10, 60, 30)
        minw = c[1].slider("Ko-sitasi minimal (garis)", 1, 10, 3)
        sel = R.head(topn)["jurnal"].tolist()
        S = set(sel)
        g = nx.Graph()
        g.add_nodes_from(sel)
        for a, b, w in P.itertuples(index=False):
            if a in S and b in S and w >= minw:
                g.add_edge(a, b, weight=w)
        pos = nx.spring_layout(g, seed=11, k=1.1 / max(len(g) ** .5, 1), weight="weight")
        ex_, ey_, wx = [], [], []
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
        st.caption("Ukuran/warna simpul = total kekuatan; garis tebal = sering dikutip bersama. Arahkan kursor untuk detail.")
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
        mp = st.slider("Ko-sitasi minimal", 1, 20, 5)
        st.dataframe(P[P["kosita"] >= mp].rename(columns={"A": "jurnal_A", "B": "jurnal_B"}).head(500), hide_index=True, **FIT)

# ================================================================ PAPER–PAPER ====
elif page == PAGES[3]:
    st.markdown("## 🔗 Hubungan paper–paper")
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
        st.caption("Seret, zoom, arahkan kursor. **Coupling** = dua paper memakai referensi yang sama; "
                   "**ko-sitasi** = dua paper dikutip bersama oleh paper lain.")
    with tabs[1]:
        jenis = st.multiselect("Jenis relasi", REL["jenis_relasi"].unique().tolist(), REL["jenis_relasi"].unique().tolist())
        mb = st.slider("Bobot minimal", 1, int(REL["bobot"].max()), 1)
        st.dataframe(REL[REL["jenis_relasi"].isin(jenis) & (REL["bobot"] >= mb)][["jenis_relasi", "bobot", "judul_1", "judul_2"]],
                     hide_index=True, **FIT)
    with tabs[2]:
        title = st.selectbox("Pilih paper", PP.sort_values("jumlah_paper_terkait_(coupling)", ascending=False)["judul"].tolist())
        row = PP[PP["judul"] == title].iloc[0]
        c = st.columns(4)
        kpi(c[0], "Tahun", int(row["tahun"]))
        kpi(c[1], "Referensi", int(row["jumlah_referensi"]))
        kpi(c[2], "Paper terkait", int(row["jumlah_paper_terkait_(coupling)"]), "coupling")
        kpi(c[3], "Dikutip korpus", int(row["dikutip_paper_korpus_lain"]))
        key = row["paper"]
        rel = REL[(REL["paper_1"] == key) | (REL["paper_2"] == key)].copy()
        rel["paper_terkait"] = rel.apply(lambda r: r["judul_2"] if r["paper_1"] == key else r["judul_1"], axis=1)
        st.markdown("##### Paper terkait terkuat")
        st.dataframe(rel.sort_values("bobot", ascending=False)[["jenis_relasi", "bobot", "paper_terkait"]].head(15), hide_index=True, **FIT)
        D = mentah()
        refs = (D["papers"].get(key) or {}).get("refs", [])
        rr = pd.DataFrame([{"judul": (D["nodes"].get(r) or {}).get("title", r), "tahun": (D["nodes"].get(r) or {}).get("year", ""),
                            "jurnal": (D["nodes"].get(r) or {}).get("venue", "")} for r in refs])
        st.markdown(f"##### Daftar referensi ({len(rr)})")
        st.dataframe(rr, hide_index=True, **FIT)

# ========================================================= REFERENSI & SITASI ====
elif page == PAGES[4]:
    st.markdown("## 🧬 Referensi & sitasi")
    refs = NODES[~NODES["di_korpus"]].copy()
    tabs = st.tabs(["Paling sering dikutip", "Graf sitasi", "Graf ko-sitasi referensi", "Pasangan ko-sitasi"])
    with tabs[0]:
        n = st.slider("Top N", 5, 30, 15)
        v = refs.sort_values("dikutip_oleh_korpus", ascending=False).head(n).copy()
        v["label"] = v["judul"].map(lambda s: cut(s, 52)) + " (" + v["tahun"].astype(str) + ")"
        fig = px.bar(v[::-1], x="dikutip_oleh_korpus", y="label", orientation="h", color="dikutip_oleh_korpus",
                     color_continuous_scale=["#312e81", "#8b5cf6", "#f472b6"], hover_data={"jurnal": True, "label": False})
        fig.update_layout(coloraxis_showscale=False, yaxis_title=None, xaxis_title="Dikutip oleh N artikel korpus")
        st.plotly_chart(dark(fig, 110 + 30 * n), **FIT)
        yy = refs[refs["dikutip_oleh_korpus"] >= 1]["tahun"].dropna()
        yy = pd.to_numeric(yy, errors="coerce").dropna().astype(int)
        yc = yy[yy >= 2000].value_counts().sort_index().reset_index()
        yc.columns = ["tahun", "referensi"]
        st.plotly_chart(dark(px.area(yc, x="tahun", y="referensi", title="Distribusi tahun terbit referensi (≥2000)"), 300), **FIT)
    with tabs[1]:
        h = html_gelap("graf_sitasi.html")
        st.caption("🔴 artikel korpus · 🔵 referensi · ukuran = berapa kali dikutip korpus")
        if h:
            show_html(h, 720)
    with tabs[2]:
        h = html_gelap("graf_kosita.html")
        st.caption("Warna = komunitas · garis tebal = sering dikutip bersama")
        if h:
            show_html(h, 720)
    with tabs[3]:
        st.dataframe(KP[["jumlah_kosita", "judul_A", "judul_B", "dikutip_bersama_oleh"]].head(300), hide_index=True, **FIT)
        st.markdown("##### 2 mitra ko-sitasi terkuat per target")
        st.dataframe(K2, hide_index=True, **FIT)

# ================================================================= PDF & GAGAL ===
elif page == PAGES[5]:
    st.markdown("## 📄 Status PDF & daftar referensi gagal")
    ok = int((UL["status"] == "berhasil").sum())
    c = st.columns(3)
    kpi(c[0], "Laporan dicari", len(UL), "reports sought")
    kpi(c[1], "PDF diperoleh", ok, f"{ok / max(len(UL), 1):.0%}")
    kpi(c[2], "Tidak diperoleh", len(UL) - ok, "reports not retrieved")
    st.write("")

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
    st.info("File PDF tidak disertakan di app ini (ukuran & hak cipta). Kategori *open access diblokir* bisa diunduh manual lewat browser.")

# ===================================================================== METODE ====
else:
    st.markdown("## ℹ️ Metode")
    q = DATA / "hasil_slr" / "kueri_dipakai.json"
    kj = json.loads(q.read_text(encoding="utf-8")) if q.exists() else {}
    st.markdown('<div class="card"><b>Alur:</b> ① pencarian Scopus (API) → ② lengkapi abstrak (OpenAlex, Semantic Scholar) → '
                '③ unduh PDF legal (Unpaywall/OpenAlex/Elsevier) → ④ ekstrak referensi (OpenAlex/Crossref) → '
                '⑤ graf sitasi, bibliographic coupling, ko-sitasi (artikel & jurnal).</div>', unsafe_allow_html=True)
    st.markdown("#### Kueri Scopus")
    st.code(kj.get("scopus", "—"), language="text")
    st.markdown("#### Istilah")
    st.markdown("""
- **Sitasi langsung**: paper A mengutip paper B.
- **Bibliographic coupling**: dua paper korpus memakai referensi yang sama.
- **Ko-sitasi**: dua referensi/jurnal dikutip **bersama** oleh paper korpus yang sama. Makin sering, makin erat hubungannya.
- **Kekuatan jurnal**: jumlah artikel korpus yang mengutip jurnal itu bersama jurnal lain, dijumlah ke semua mitra.
""")
    st.markdown("#### Keterbatasan")
    st.markdown("""
- Korpus kecil (63 artikel) → banyak pasangan ko-sitasi hanya 1–2.
- Sebagian artikel tanpa daftar referensi di OpenAlex/Crossref; sebagian PDF berbayar tidak terunduh.
- Nama venue dinormalkan (huruf kecil, tanpa tanda baca), tetapi variasi nama (mis. singkatan konferensi) bisa tetap terpisah.
- arXiv dihitung sebagai venue; kecualikan di tab Ko-sitasi Jurnal bila perlu.
""")
    st.markdown("#### Unduh graf lengkap")
    c = st.columns(3)
    for col, f in zip(c, ["graf_sitasi.gexf", "graf_sitasi.graphml", "ringkasan_graf.txt"]):
        p = DATA / "hasil_graf" / f
        if p.exists():
            col.download_button(f"⬇️ {f}", p.read_bytes(), f)