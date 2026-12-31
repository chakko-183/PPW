"""
Engine ringan TF-IDF, Cosine Similarity, TextRank & PageRank Kalimat
(tanpa dependensi scipy / scikit-learn agar aman di Docker & Streamlit Cloud).
"""

from collections import Counter
import html as html_lib
import ipaddress
import json
import math
from pathlib import Path
import re
import socket
from urllib.parse import urljoin, urlparse

import networkx as nx
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "id,en;q=0.9",
}

STOPWORDS_ID = frozenset({
    "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "adalah",
    "ini", "itu", "atau", "dalam", "sebagai", "oleh", "dapat", "juga",
    "tidak", "nggak", "gak", "tak", "seperti", "tersebut", "akan", "secara", "lebih",
    "suatu", "bahwa", "saat", "sudah", "udah", "bisa", "ada", "karena", "namun",
    "tapi", "tetapi", "jika", "bila", "agar", "masih", "saya", "aku", "ia", "dia",
    "mereka", "kita", "kami", "nya", "jadi", "pas", "terus", "lalu", "kemudian",
    "ketika", "usai", "setelah", "sebelum", "selama", "hingga", "sampai", "hanya",
    "cuma", "memang", "lagi", "sangat", "cukup", "begitu", "apa", "semua", "setiap",
    "beberapa", "lain", "pun", "hal", "kata", "mengaku", "ujar", "jelas", "lanjutnya",
    "pungkasnya", "tambahnya", "tulis", "dikutip", "minggu", "senin", "selasa",
    "rabu", "kamis", "jumat", "sabtu", "hari", "orang", "seorang", "tahun",
})

CONTOH_DOKUMEN_TEXTRANK = (
    "Pemerintah mulai menyarankan masyarakat untuk menggunakan masker kain meski dalam keadaan sehat. "
    "Hal ini mengikuti rekomendasi dari organisasi kesehatan dunia (WHO). "
    "\"Mulai hari ini, sesuai rekomendasi dari WHO, kita jalankan masker untuk semua. "
    "Semua harus menggunakan masker,\" kata juru bicara pemerintah untuk penanganan virus corona COVID-19, Achmad Yurianto, Minggu (5/4/2020). "
    "Penelitian yang dilakukan oleh Davies et al di Inggris menyebutkan bahwa masker kain buatan rumah memiliki efektivitas untuk menyaring partikel berukuran 0,06-1 mikron sebesar 71 persen sementara untuk partikel berukuran besar yakni 79 persen. "
    "Penggunaan masker kain dianjurkan juru bicara pemerintah dalam penanganan virus corona COVID-19, Achmad Yurianto, untuk masyarakat. "
    "Hal ini demi menjaga keamanan stok masker bedah bagi tenaga medis yang lebih membutuhkan. "
    "Masker kain bisa dipakai beberapa kali dengan catatan untuk selalu memastikan masker tersebut bersih. "
    "Rutinlah mencuci masker kain dan tidak memakainya lebih dari empat jam. "
    "\"Karena, masker kain tidak bisa memproteksi masuknya semua partikel, dan tidak disarankan bagi tenaga medis dengan alasan 40-90 persen partikel masih bisa menembus masker kain,\" jelas dr Erlina dalam konferensi pers dalam jaringan di BNPB, Rabu (1/4/2020)."
)

CONTOH_DOKUMEN_PAGERANK = (
    "Andrea Dian akhirnya sembuh setelah menjalani tiga minggu perawatan melawan virus corona COVID-19. "
    "Kini Andrea Dian melepas rindu bersama sang suami, Ganindra Bimo dan mengunggah foto berdua. "
    "Kabar membahagiakan tersebut diunggah Andrea Dian lewat akun Instagram pribadinya. "
    "Setelah melalui 3 minggu perawatan, akhirnya Andrea Dian dinyatakan sembuh dari COVID-19 setelah dua hasil tes terakhirnya negatif. "
    "Dalam berbagai kesempatan, juru bicara pemerintah untuk penanganan virus corona COVID-19, Achmad Yurianto, menjelaskan bahwa pasien dinyatakan sembuh apabila dalam 2 kali pemeriksaan hasilnya selalu negatif. "
    "Pemeriksaan dilakukan dengan PCR (Polymerase Chain Reaction). "
    "Diyakini, seseorang yang telah dinyatakan sembuh dari virus corona COVID-19 akan membentuk kekebalan sehingga tidak mudah terinfeksi. "
    "Meski ada beberapa laporan menyebut ada pasien yang terinfeksi untuk kedua kalinya, butuh penelitian lebih lanjut untuk memastikan adanya risiko reinfeksi. "
    "Pasien yang telah sembuh dari virus COVID-19 diharapkan tetap menjaga daya tahan tubuh dan protokol kesehatan."
)


def cari_csv_crawling():
    """Cari Data crawling/df_berita_hasil_crawling.csv di beberapa lokasi wajar."""
    here = Path(__file__).resolve()
    kandidat = [
        here.parent / "Data crawling" / "df_berita_hasil_crawling.csv",
        here.parent.parent / "Data crawling" / "df_berita_hasil_crawling.csv",
        here.parent.parent.parent / "Data crawling" / "df_berita_hasil_crawling.csv",
    ]
    for p in kandidat:
        if p.exists():
            return p
    return None


def muat_daftar_crawling():
    """Muat DataFrame berita hasil crawling jika file CSV tersedia."""
    p = cari_csv_crawling()
    if p is None:
        return None, None
    try:
        return pd.read_csv(p), p
    except Exception:
        return None, p


def _host_aman(host):
    try:
        for info in socket.getaddrinfo(host, None):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False
        return True
    except socket.gaierror:
        return False


def ambil_artikel_url(url, timeout=15):
    """Crawl satu URL artikel dan ekstrak judul serta daftar paragrafnya."""
    cur = url.strip()
    if not re.match(r"^https?://", cur, re.IGNORECASE):
        cur = "https://" + cur
    resp = None
    for _ in range(5):
        host = urlparse(cur).hostname
        if not host or not _host_aman(host):
            raise ValueError("Host URL tidak valid atau tidak dapat diakses.")
        r = requests.get(cur, headers=HEADERS, timeout=timeout, allow_redirects=False)
        if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("Location"):
            cur = urljoin(cur, r.headers["Location"])
            continue
        resp = r
        break
    if resp is None:
        raise ValueError("Terlalu banyak redirect pada URL.")
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    h1 = soup.find("h1")
    title = h1.get_text(" ", strip=True) if h1 else cur
    body = soup.find("div", class_="detail__body-text") or soup.find("article") or soup
    paragraphs = [
        re.sub(r"\s+", " ", re.sub(r"\[\d+\]", "", p.get_text(" ", strip=True))).strip()
        for p in body.find_all("p")
        if len(p.get_text(strip=True)) > 35
        and not p.get_text(strip=True).lower().startswith(("baca juga", "simak video", "lihat juga", "saksikan video", "simak juga"))
    ]
    return title, paragraphs


def pecah_kalimat(text, min_len=25):
    """Pecah teks menjadi daftar kalimat tanpa memotong kutipan di tengah."""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if not clean:
        return []
    parts = re.split(r'(?<=[.!?])(?:["\u201d\u2019])?\s+(?=[A-Z0-9"\u201c])', clean)
    hasil = []
    for s in parts:
        s = s.strip()
        if len(s) >= min_len:
            if s.count('"') == 1:
                s = s.replace('"', "").strip()
            hasil.append(s)
    if not hasil and len(clean) >= 10:
        hasil = [clean]
    return hasil


def hitung_tfidf_cosine(sentences, stopwords=STOPWORDS_ID, zero_diag=True):
    """Hitung matriks TF-IDF (L2 + smooth IDF) dan matriks Cosine Similarity antarkalimat."""
    tokenized = []
    vocab_set = set()
    for s in sentences:
        cleaned = re.sub(r"[^a-z0-9\s]", " ", s.lower())
        toks = [t for t in re.findall(r"[a-z0-9]{2,}", cleaned) if t not in stopwords]
        tokenized.append(toks)
        vocab_set.update(toks)

    vocab = sorted(vocab_set)
    n_docs = len(sentences)
    n_vocab = len(vocab)
    if n_docs == 0 or n_vocab == 0:
        return np.zeros((n_docs, 0)), np.zeros((n_docs, n_docs)), vocab

    col_idx = {term: j for j, term in enumerate(vocab)}
    df = Counter()
    tf_mat = np.zeros((n_docs, n_vocab), dtype=float)
    for i, toks in enumerate(tokenized):
        counts = Counter(toks)
        for term, cnt in counts.items():
            tf_mat[i, col_idx[term]] = float(cnt)
            df[term] += 1

    idf = np.array([math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0 for term in vocab], dtype=float)
    tfidf = tf_mat * idf
    norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    tfidf_norm = tfidf / norms
    W = tfidf_norm @ tfidf_norm.T
    W = np.clip(W, 0.0, 1.0)
    if zero_diag and n_docs > 0:
        np.fill_diagonal(W, 0.0)
    return tfidf_norm, W, vocab


def bangun_graf_kalimat(sentences, W, threshold=0.20, drop_isolates=True):
    """Bangun graf awal (bobot > 0) lalu filter sisi < threshold (opsional buang simpul terisolasi)."""
    G_awal = nx.Graph()
    for i, s in enumerate(sentences):
        G_awal.add_node(f"K{i+1}", teks=s, urutan=i + 1)

    edges_kept, edges_removed = [], []
    n = len(sentences)
    for i in range(n):
        for j in range(i + 1, n):
            w = float(W[i, j])
            if w > 0.0:
                u, v = f"K{i+1}", f"K{j+1}"
                G_awal.add_edge(u, v, weight=w)
                rec = {"Kalimat 1": u, "Kalimat 2": v, "Skor Kemiripan": round(w, 4)}
                if w >= threshold:
                    edges_kept.append(rec)
                else:
                    edges_removed.append(rec)

    G_filtered = G_awal.copy()
    to_drop = [(u, v) for u, v, d in G_filtered.edges(data=True) if d["weight"] < threshold]
    G_filtered.remove_edges_from(to_drop)
    isolates = sorted(nx.isolates(G_filtered), key=lambda k: int(k[1:]))
    if drop_isolates:
        G_filtered.remove_nodes_from(isolates)

    df_kept = (
        pd.DataFrame(edges_kept).sort_values("Skor Kemiripan", ascending=False).reset_index(drop=True)
        if edges_kept else pd.DataFrame(columns=["Kalimat 1", "Kalimat 2", "Skor Kemiripan"])
    )
    df_removed = (
        pd.DataFrame(edges_removed).sort_values("Skor Kemiripan", ascending=False).reset_index(drop=True)
        if edges_removed else pd.DataFrame(columns=["Kalimat 1", "Kalimat 2", "Skor Kemiripan"])
    )
    return G_awal, G_filtered, df_kept, df_removed, isolates


def pagerank_berbobot(graph, damping=0.85, max_iter=120, tol=1e-8):
    """Rumus PageRank / TextRank berbobot (aman tanpa scipy)."""
    nodes = list(graph.nodes())
    n = len(nodes)
    if n == 0:
        return {}
    idx = {v: i for i, v in enumerate(nodes)}
    out_w = [0.0] * n
    edges = []
    for u, v, d in graph.edges(data=True):
        w = float(d.get("weight", 1.0))
        iu, iv = idx[u], idx[v]
        edges.append((iu, iv, w))
        edges.append((iv, iu, w))
        out_w[iu] += w
        out_w[iv] += w
    pr = [1.0 / n] * n
    for _ in range(max_iter):
        dangling = sum(pr[i] for i in range(n) if out_w[i] == 0.0)
        base = (1.0 - damping) / n + damping * dangling / n
        nxt = [base] * n
        for iu, iv, w in edges:
            if out_w[iu] > 0.0:
                nxt[iv] += damping * pr[iu] * w / out_w[iu]
        if sum(abs(a - b) for a, b in zip(nxt, pr)) < tol:
            pr = nxt
            break
        pr = nxt
    return {nodes[i]: pr[i] for i in range(n)}


def buat_tabel_peringkat(sentences, G_filtered, scores_aktif, top_k=4, threshold=0.20, drop_isolates=True):
    """Susun DataFrame peringkat kalimat dengan kolom Keputusan (Dipilih / Tidak dipilih / Dibuang)."""
    ranked_aktif = sorted(
        G_filtered.nodes(),
        key=lambda n: (scores_aktif.get(n, 0.0), G_filtered.degree(n, weight="weight")),
        reverse=True,
    )
    top_nodes = set(ranked_aktif[:max(1, min(top_k, len(ranked_aktif)))]) if ranked_aktif else set()

    rows = []
    for i, s in enumerate(sentences):
        nid = f"K{i+1}"
        if nid in G_filtered:
            sc = scores_aktif.get(nid, 0.0)
            deg = G_filtered.degree(nid)
            wdeg = G_filtered.degree(nid, weight="weight")
            kep = "Dipilih" if nid in top_nodes else "Tidak dipilih"
        else:
            sc, deg, wdeg = 0.0, 0, 0.0
            kep = f"Dibuang (terisolasi < {threshold:.2f})" if drop_isolates else "Tidak dipilih"
        rows.append({
            "Kalimat": nid,
            "Urutan": i + 1,
            "Skor": round(sc, 4),
            "Degree": deg,
            "Weighted Degree": round(wdeg, 4),
            "Keputusan": kep,
            "Isi Kalimat": s,
        })

    df_rank = pd.DataFrame(rows).sort_values(["Skor", "Weighted Degree", "Urutan"], ascending=[False, False, True]).reset_index(drop=True)
    df_rank.index = pd.RangeIndex(1, len(df_rank) + 1, name="Peringkat")
    summary_df = df_rank[df_rank["Keputusan"] == "Dipilih"].sort_values("Urutan")
    return df_rank, summary_df, top_nodes


def render_vis_kalimat_html(graph, scores_map, top_set, judul, threshold_val, isolated_set=(), mode="filtered", height=540):
    """Buat HTML graf interaktif vis-network untuk disematkan ke Streamlit."""
    vals = list(scores_map.values()) or [1.0]
    vmax, vmin = max(vals) or 1.0, min(vals) or 0.0
    span = (vmax - vmin) or 1.0

    nodes_js = []
    for n in graph.nodes():
        sc = scores_map.get(n, 0.0)
        deg = graph.degree(n)
        wdeg = graph.degree(n, weight="weight")
        teks = graph.nodes[n]["teks"]
        is_top = n in top_set
        is_drop_node = (mode == "before" and n in isolated_set)
        if mode == "filtered":
            bg = "#f97316" if is_top else ("#38bdf8" if deg > 0 else "#64748b")
            border = "#fef08a" if is_top else "#e2e8f0"
            lbl = f"{n}\n{sc:.3f}"
            val = 16 + 24 * ((sc - vmin) / span)
        else:
            bg = "#94a3b8" if is_drop_node else "#38bdf8"
            border = "#fca5a5" if is_drop_node else "#e2e8f0"
            lbl = n
            val = 15 + min(deg, 10) * 1.4

        nodes_js.append({
            "id": n,
            "label": lbl,
            "value": val,
            "color": {"background": bg, "border": border, "highlight": {"background": "#fbbf24", "border": "#ffffff"}},
            "borderWidth": 3 if (mode == "filtered" and is_top) else 1.5,
            "font": {"color": "#f8fafc", "size": 12, "bold": is_top and mode == "filtered"},
            "title": f"{n} (Kalimat ke-{graph.nodes[n]['urutan']})\nSkor: {sc:.4f} | Degree: {deg} | Weighted Degree: {wdeg:.4f}\n{teks}",
            "meta": {
                "node": n,
                "urutan": graph.nodes[n]["urutan"],
                "sc": round(sc, 4),
                "deg": deg,
                "wdeg": round(wdeg, 4),
                "top": is_top and mode == "filtered",
                "drop": is_drop_node,
                "teks": teks,
            },
        })

    edges_js = []
    for u, v, d in graph.edges(data=True):
        w = float(d["weight"])
        is_drop = w < threshold_val
        edges_js.append({
            "from": u,
            "to": v,
            "value": w,
            "width": 1.0 if is_drop else (1.8 + 7.5 * w),
            "dashes": bool(is_drop),
            "label": "" if is_drop else f"{w:.2f}",
            "font": {"color": "#cbd5e1", "size": 11, "strokeWidth": 3, "strokeColor": "#0f172a"},
            "color": {"color": "rgba(248,113,113,0.42)" if is_drop else "#38bdf8", "highlight": "#fbbf24", "hover": "#fbbf24"},
            "title": f"{u} <-> {v}\nSkor Kemiripan: {w:.4f}" + (f" (DIBUANG < {threshold_val:.2f})" if is_drop else f" (DIPERTAHANKAN >= {threshold_val:.2f})"),
        })

    payload = json.dumps({"nodes": nodes_js, "edges": edges_js}, ensure_ascii=False)
    safe_title = html_lib.escape(judul)
    if mode == "before":
        legend = (
            f'<span><i class="dot" style="background:#38bdf8;"></i>Simpul &amp; Sisi &ge; {threshold_val:.2f} (Dipertahankan)</span>'
            f'<span><i class="dot" style="background:#94a3b8;border:1px solid #fca5a5;"></i>Simpul Tanpa Sisi &ge; {threshold_val:.2f} (Dibuang)</span>'
            f'<span><i class="dot" style="background:#f87171;"></i>Sisi &lt; {threshold_val:.2f} (Dibuang)</span>'
        )
    else:
        legend = (
            f'<span><i class="dot" style="background:#f97316;border:1px solid #fef08a;"></i>Dipilih (Top {len(top_set)})</span>'
            f'<span><i class="dot" style="background:#38bdf8;"></i>Terhubung (&ge; {threshold_val:.2f})</span>'
            '<span><i class="dot" style="background:#64748b;"></i>Terisolasi</span>'
        )

    return f"""<!DOCTYPE html><html lang="id"><head><meta charset="utf-8"><style>
*{{box-sizing:border-box;margin:0;padding:0}}body{{background:#0f172a;color:#e2e8f0;font-family:Inter,'Segoe UI',sans-serif;overflow:hidden}}
.topbar{{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:9px 14px;background:#1e293b;border-bottom:1px solid #334155;font-size:13px}}
.title{{font-weight:600;color:#f8fafc;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
.controls{{display:flex;align-items:center;gap:6px;flex-shrink:0}}
.search{{background:#0f172a;color:#f8fafc;border:1px solid #475569;border-radius:6px;padding:4px 8px;font-size:11.5px;width:140px}}
button{{background:#334155;color:#f8fafc;border:1px solid #475569;border-radius:6px;padding:4px 9px;font-size:11.5px;cursor:pointer}}
.legendbar{{display:flex;flex-wrap:wrap;gap:12px;padding:6px 14px;background:#162033;border-bottom:1px solid #1e293b;font-size:11.5px;color:#cbd5e1}}
.dot{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px;vertical-align:middle}}
#net{{width:100%;height:{height - 136}px;background:radial-gradient(circle at 50% 45%,#162033 0%,#0f172a 100%)}}
.info{{height:64px;padding:8px 14px;background:#1e293b;border-top:1px solid #334155;font-size:12px;line-height:1.42;overflow-y:auto;color:#cbd5e1}}
.info strong{{color:#fbbf24}}
</style><script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script></head><body>
<div class="topbar"><div class="title">{safe_title}</div><div class="controls">
<input class="search" type="text" placeholder="Cari K1 / kata..." oninput="cariNode(this.value)">
<button onclick="net.fit({{animation:true}})">Reset View</button><button id="btnPhys" onclick="togglePhys()">Pause Physics</button>
</div></div><div class="legendbar">{legend}</div><div id="net"></div>
<div class="info" id="info"><strong>Graf Interaktif:</strong> Seret simpul, scroll untuk zoom, ketik di kotak pencarian, atau <b>klik/hover simpul</b> untuk membaca isi kalimat lengkap.</div>
<script>
const DATA={payload};const nodesDS=new vis.DataSet(DATA.nodes),edgesDS=new vis.DataSet(DATA.edges);let physOn=true;
const net=new vis.Network(document.getElementById('net'),{{nodes:nodesDS,edges:edgesDS}},{{
  nodes:{{shape:'dot',scaling:{{min:14,max:38}}}},edges:{{smooth:{{type:'continuous'}}}},
  interaction:{{hover:true,navigationButtons:true,tooltipDelay:120,hideEdgesOnDrag:true}},
  physics:{{enabled:true,barnesHut:{{gravitationalConstant:-3200,springLength:135,springConstant:0.04,damping:0.25}},stabilization:{{iterations:180,fit:true}}}}
}});
net.once('stabilizationIterationsDone',()=>{{physOn=false;net.setOptions({{physics:{{enabled:false}}}});document.getElementById('btnPhys').textContent='Resume Physics';}});
function togglePhys(){{physOn=!physOn;net.setOptions({{physics:{{enabled:physOn}}}});document.getElementById('btnPhys').textContent=physOn?'Pause Physics':'Resume Physics';}}
function esc(s){{return String(s||'').replace(/</g,'&lt;').replace(/>/g,'&gt;');}}
function showMeta(id){{const n=nodesDS.get(id);if(!n||!n.meta)return;const m=n.meta;const st=m.top?' [Dipilih]':(m.drop?' [Dibuang]':'');
document.getElementById('info').innerHTML='<strong>'+m.node+st+'</strong> &middot; Skor: <b>'+m.sc+'</b> &middot; Degree: <b>'+m.deg+'</b> &middot; Weighted Degree: <b>'+m.wdeg+'</b><br>'+esc(m.teks);}}
function cariNode(q){{q=(q||'').trim().toLowerCase();if(!q){{net.unselectAll();return;}}const hit=DATA.nodes.find(n=>n.meta&&(n.meta.node.toLowerCase()===q||n.meta.teks.toLowerCase().includes(q)));if(hit){{net.selectNodes([hit.id]);net.focus(hit.id,{{scale:1.35,animation:{{duration:350}}}});showMeta(hit.id);}}}}
net.on('click',p=>{{if(p.nodes.length)showMeta(p.nodes[0]);}});net.on('hoverNode',p=>showMeta(p.node));
</script></body></html>"""
