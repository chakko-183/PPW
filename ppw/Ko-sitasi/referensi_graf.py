#!/usr/bin/env python3
"""
referensi_graf.py — Ekstrak daftar referensi tiap artikel, bangun graf sitasi,
dan analisis KO-SITASI (co-citation).

Alur:
  TAHAP "ambil"   : untuk tiap DOI di hasil_gabungan.csv, ambil daftar referensinya
                    (OpenAlex; cadangan Crossref), lalu lengkapi metadata tiap referensi
                    (judul, tahun, jurnal). Disimpan di referensi_mentah.json
  TAHAP "analisis": bangun graf & hitung ko-sitasi dari referensi_mentah.json

Istilah:
  Sitasi            : artikel korpus C mengutip referensi R   (C -> R)
  Ko-sitasi         : referensi A dan B dikutip BERSAMA oleh artikel C yang sama.
                      Makin banyak artikel yang mengutip keduanya, makin kuat hubungan A-B.
  Bibliographic coupling: dua artikel korpus yang memakai referensi yang sama.
  "2 jurnal yang terhubung": untuk sebuah jurnal/artikel target, 2 mitra ko-sitasi terkuatnya.

Pemakaian:
  pip install requests networkx matplotlib
  py referensi_graf.py --email anda@kampus.ac.id
  py referensi_graf.py --email anda@kampus.ac.id --tahap analisis          # tanpa unduh ulang
  py referensi_graf.py --email anda@kampus.ac.id --target 10.xxxx/abc      # target = DOI
  py referensi_graf.py --email anda@kampus.ac.id --target "IEEE Access"    # target = nama jurnal/judul
  py referensi_graf.py --min-kosita 2 --maks-node 80 --mitra 2

Keluaran (folder --out, bawaan: hasil_graf):
  referensi_mentah.json            data mentah (bisa dipakai ulang)
  edges_sitasi.csv  nodes.csv      daftar sisi & simpul graf sitasi (+ pagerank, komunitas)
  kosita_pasangan.csv              pasangan referensi yang dikutip bersama (artikel-level)
  kosita_jurnal.csv                pasangan JURNAL yang dikutip bersama
  jurnal_peringkat_kosita.csv/.png PERINGKAT jurnal berdasarkan total ko-sitasi (tertinggi di atas)
  relasi_paper_paper.csv           semua relasi paper-paper (sitasi langsung, coupling, ko-sitasi)
  hubungan_per_paper.csv           ringkasan hubungan tiap paper korpus
  graf_paper_paper.html/.png       graf hubungan paper-paper (3 jenis relasi, beda warna)
  graf_jurnal.html                 graf ko-sitasi antar-jurnal
  kosita_2mitra.csv                2 mitra ko-sitasi terkuat untuk target (dan 10 simpul teratas)
  bibcoupling.csv                  pasangan artikel korpus yang berbagi referensi
  graf_sitasi.graphml / .gexf      untuk Gephi / VOSviewer / Cytoscape
  graf_sitasi.html, graf_kosita.html   graf interaktif (buka di browser, perlu internet)
  graf_kosita.png                  gambar statis
  ringkasan_graf.txt               ringkasan angka
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

OA = "https://api.openalex.org"
UA = "slr-graf/1.0"


def log(m):
    print(f"[{dt.datetime.now():%H:%M:%S}] {m}", flush=True)


def norm_doi(d):
    d = (d or "").strip().lower()
    return re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", d)


def short(s, n=45):
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


# ============================================================================
# TAHAP 1: AMBIL REFERENSI
# ============================================================================
class Net:
    def __init__(self, cache_dir, email):
        import requests
        self.s = requests.Session()
        self.s.headers["User-Agent"] = f"{UA} (mailto:{email})"
        self.email = email
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def get(self, url, params=None, tries=4):
        key = hashlib.md5((url + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()
        p = self.dir / f"{key}.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        for a in range(tries):
            try:
                r = self.s.get(url, params=params, timeout=60)
            except Exception as e:
                log(f"  galat jaringan ({type(e).__name__}), ulangi...")
                time.sleep(2 ** a)
                continue
            if r.status_code == 200:
                data = r.json()
                p.write_text(json.dumps(data), encoding="utf-8")
                time.sleep(0.12)
                return data
            if r.status_code == 404:
                p.write_text("null", encoding="utf-8")
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** a * 2)
                continue
            log(f"  HTTP {r.status_code} untuk {url}")
            return None
        return None


def venue_of(w):
    loc = (w or {}).get("primary_location") or {}
    return ((loc.get("source") or {}).get("display_name")) or ""


def crossref_refs(net, doi):
    d = net.get(f"https://api.crossref.org/works/{doi}", {"mailto": net.email})
    out = []
    for x in ((d or {}).get("message") or {}).get("reference") or []:
        rd = norm_doi(x.get("DOI", ""))
        if rd:
            out.append({"doi": rd, "title": x.get("article-title") or x.get("unstructured", ""),
                        "year": str(x.get("year", "") or ""), "venue": x.get("journal-title", "") or ""})
    return out


def tahap_ambil(args, out):
    rows = list(csv.DictReader(open(args.csv, encoding="utf-8-sig", newline="")))
    if args.limit:
        rows = rows[: args.limit]
    net = Net(out / "cache", args.email)
    log(f"{len(rows)} artikel; mengambil daftar referensi...")
    papers, nodes, wid_key = {}, {}, {}
    pending = {}          # key paper -> daftar W-id referensi
    cr_refs = {}          # key paper -> referensi dari Crossref (sudah berisi metadata)
    for i, r in enumerate(rows, 1):
        doi = norm_doi(r.get("doi"))
        key = doi or "judul:" + hashlib.md5(r.get("title", "").lower().encode()).hexdigest()[:10]
        info = {"title": r.get("title", ""), "year": r.get("year", ""),
                "venue": r.get("journal", ""), "doi": doi, "refs": [], "sumber_ref": "tidak ada"}
        papers[key] = info
        if not doi:
            info["sumber_ref"] = "tanpa DOI"
            continue
        w = net.get(f"{OA}/works/doi:{doi}", {"mailto": args.email,
                    "select": "id,title,publication_year,primary_location,referenced_works,cited_by_count"})
        if w and w.get("referenced_works"):
            info["sumber_ref"] = "OpenAlex"
            wid_key[w["id"]] = key
            pending[key] = [x for x in w["referenced_works"]]
            if venue_of(w):
                info["venue"] = venue_of(w)
        else:
            cr = crossref_refs(net, doi)
            if cr:
                info["sumber_ref"] = "Crossref"
                cr_refs[key] = cr
        if i % 10 == 0 or i == len(rows):
            log(f"  [{i}/{len(rows)}] {info['sumber_ref']:<10} {short(info['title'], 50)}")

    # lengkapi metadata referensi OpenAlex (50 per permintaan)
    wids = sorted({w for v in pending.values() for w in v})
    log(f"Melengkapi metadata {len(wids)} referensi unik...")
    for i in range(0, len(wids), 50):
        batch = wids[i:i + 50]
        ids = "|".join(w.rsplit("/", 1)[-1] for w in batch)
        d = net.get(f"{OA}/works", {"filter": f"openalex_id:{ids}", "per-page": 50, "mailto": args.email,
                    "select": "id,doi,title,publication_year,primary_location,cited_by_count"})
        for w in (d or {}).get("results", []):
            k = norm_doi(w.get("doi")) or w["id"].rsplit("/", 1)[-1]
            wid_key[w["id"]] = k
            nodes[k] = {"title": w.get("title") or "", "year": str(w.get("publication_year") or ""),
                        "venue": venue_of(w), "doi": norm_doi(w.get("doi")),
                        "cited_by_count": w.get("cited_by_count") or 0}
    for key, lst in pending.items():
        refs = []
        for w in lst:
            k = wid_key.get(w)
            if k and k != key and k not in refs:
                refs.append(k)
        papers[key]["refs"] = refs
    for key, lst in cr_refs.items():
        refs = []
        for x in lst:
            if x["doi"] != key and x["doi"] not in refs:
                refs.append(x["doi"])
                nodes.setdefault(x["doi"], {"title": x["title"], "year": x["year"], "venue": x["venue"],
                                            "doi": x["doi"], "cited_by_count": 0})
        papers[key]["refs"] = refs
    for key, p in papers.items():       # artikel korpus juga jadi simpul
        nodes.setdefault(key, {"title": p["title"], "year": p["year"], "venue": p["venue"],
                               "doi": p["doi"], "cited_by_count": 0})
    (out / "referensi_mentah.json").write_text(
        json.dumps({"dibuat": str(dt.date.today()), "papers": papers, "nodes": nodes},
                   ensure_ascii=False), encoding="utf-8")
    n_ok = sum(1 for p in papers.values() if p["refs"])
    log(f"Selesai: {n_ok}/{len(papers)} artikel punya daftar referensi.")


# ============================================================================
# TAHAP 2: ANALISIS
# ============================================================================
def label(nodes, k):
    n = nodes.get(k, {})
    return f"{short(n.get('title') or k, 40)} ({n.get('year') or 'n.d.'})"


def top_partners(pair_counts, target, k, tiebreak):
    cand = []
    for (a, b), c in pair_counts.items():
        if a == target:
            cand.append((b, c))
        elif b == target:
            cand.append((a, c))
    cand.sort(key=lambda x: (-x[1], -tiebreak.get(x[0], 0)))
    return cand[:k]


def html_graph(path, title, nodes_js, edges_js, directed=False,
               note="ukuran simpul = jumlah hubungan; arahkan kursor untuk detail"):
    arrows = "arrows:'to'," if directed else ""
    data = json.dumps({"n": nodes_js, "e": edges_js}, ensure_ascii=False).replace("</", "<\\/")
    Path(path).write_text(f"""<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>body{{margin:0;font-family:sans-serif}}#h{{padding:8px 14px;background:#eee}}#g{{height:92vh}}</style></head>
<body><div id="h"><b>{title}</b> — {note}</div>
<div id="g"></div><script>
const D={data};
new vis.Network(document.getElementById('g'),{{nodes:new vis.DataSet(D.n),edges:new vis.DataSet(D.e)}},
{{nodes:{{shape:'dot',font:{{size:11}}}},edges:{{{arrows}smooth:false,color:{{opacity:.5}}}},
physics:{{solver:'forceAtlas2Based',stabilization:{{iterations:200}}}},interaction:{{hover:true}}}});
</script></body></html>""", encoding="utf-8")


def tahap_analisis(args, out):
    try:
        import networkx as nx
        from networkx.algorithms import community
    except ImportError:
        sys.exit("Modul belum ada. Jalankan: pip install networkx matplotlib")
    src = out / "referensi_mentah.json"
    if not src.exists():
        sys.exit(f"{src} tidak ada. Jalankan tahap 'ambil' dulu.")
    D = json.loads(src.read_text(encoding="utf-8"))
    papers, nodes = D["papers"], D["nodes"]
    corpus = set(papers)
    palette = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac"]

    # ---- graf sitasi (terarah): artikel korpus -> referensi ----
    DG = nx.DiGraph()
    cited_by = defaultdict(set)
    for c, p in papers.items():
        DG.add_node(c)
        for r in p["refs"]:
            DG.add_edge(c, r)
            cited_by[r].add(c)
    indeg = {k: len(v) for k, v in cited_by.items()}
    pr = nx.pagerank(DG) if DG.number_of_edges() else {}

    # ---- ko-sitasi artikel-level ----
    cocit = Counter()
    for c, p in papers.items():
        for a, b in combinations(sorted(set(p["refs"])), 2):
            cocit[(a, b)] += 1
    CG = nx.Graph()
    for (a, b), w_ in cocit.items():
        if w_ >= args.min_kosita:
            CG.add_edge(a, b, weight=w_)
    comm = {}
    if CG.number_of_edges():
        for i, cset in enumerate(community.greedy_modularity_communities(CG, weight="weight")):
            for k in cset:
                comm[k] = i

    # ---- ko-sitasi jurnal-level (nama jurnal dinormalkan: huruf kecil, tanpa tanda baca) ----
    vdisp = {}

    def vn(v):
        k = re.sub(r"[^a-z0-9]+", " ", (v or "").lower()).strip()
        if k and k not in vdisp:
            vdisp[k] = (v or "").strip()
        return k

    vpair, vcount = Counter(), Counter()
    for c, p in papers.items():
        vs = sorted({vn(nodes[r].get("venue")) for r in p["refs"] if r in nodes} - {""})
        for a, b in combinations(vs, 2):
            vpair[(a, b)] += 1          # jumlah artikel korpus yang mengutip KEDUA jurnal
    for r, cs in cited_by.items():
        v = vn(nodes.get(r, {}).get("venue"))
        if v:
            vcount[v] += len(cs)
    vstr, vpart = Counter(), defaultdict(Counter)
    for (a, b), c_ in vpair.items():
        vstr[a] += c_
        vstr[b] += c_
        vpart[a][b] = c_
        vpart[b][a] = c_

    # ---- bibliographic coupling (artikel korpus berbagi referensi) ----
    bc = Counter()
    for r, cs in cited_by.items():
        if len(cs) >= 2:
            for a, b in combinations(sorted(cs), 2):
                bc[(a, b)] += 1
    nb = defaultdict(Counter)
    for (a, b), c_ in bc.items():
        nb[a][b] = c_
        nb[b][a] = c_

    # ---- relasi paper <-> paper (3 jenis) ----
    rel = [(c, r, "sitasi_langsung", 1) for c, p in papers.items() for r in p["refs"] if r in corpus]
    rel += [(a, b, "bibliographic_coupling", c_) for (a, b), c_ in bc.items()]
    rel += [(a, b, "ko_sitasi", c_) for (a, b), c_ in cocit.items() if a in corpus and b in corpus]
    rel.sort(key=lambda x: -x[3])

    def w(path, header, rows):
        with open(out / path, "w", newline="", encoding="utf-8-sig") as f:
            cw = csv.writer(f)
            cw.writerow(header)
            cw.writerows(rows)

    def tl(k):
        return nodes.get(k, {}).get("title", "")

    w("nodes.csv", ["key", "doi", "judul", "tahun", "jurnal", "di_korpus", "dikutip_oleh_korpus",
                    "pagerank", "komunitas_kosita", "cited_by_count_global"],
      [[k, n.get("doi", ""), n.get("title", ""), n.get("year", ""), n.get("venue", ""),
        k in corpus, indeg.get(k, 0), round(pr.get(k, 0), 6), comm.get(k, ""),
        n.get("cited_by_count", 0)] for k, n in nodes.items()])
    w("edges_sitasi.csv", ["artikel_korpus", "mengutip"], [[c, r] for c, p in papers.items() for r in p["refs"]])
    pairs = sorted(cocit.items(), key=lambda x: -x[1])
    w("kosita_pasangan.csv", ["referensi_A", "referensi_B", "jumlah_kosita", "judul_A", "judul_B", "dikutip_bersama_oleh"],
      [[a, b, c_, tl(a), tl(b), " | ".join(short(papers[x]["title"], 60) for x in sorted(cited_by[a] & cited_by[b]))]
       for (a, b), c_ in pairs if c_ >= args.min_kosita])
    w("bibcoupling.csv", ["artikel_1", "artikel_2", "referensi_bersama", "judul_1", "judul_2"],
      [[a, b, c_, papers[a]["title"], papers[b]["title"]] for (a, b), c_ in sorted(bc.items(), key=lambda x: -x[1])])
    w("relasi_paper_paper.csv", ["paper_1", "paper_2", "jenis_relasi", "bobot", "judul_1", "judul_2"],
      [[a, b, t, c_, tl(a), tl(b)] for a, b, t, c_ in rel])
    rows_pp = []
    for c, p in papers.items():
        top = nb[c].most_common(1)
        rows_pp.append([c, p["title"], p["year"], len(p["refs"]), indeg.get(c, 0), len(nb[c]),
                        sum(nb[c].values()), tl(top[0][0]) if top else "", top[0][1] if top else 0])
    rows_pp.sort(key=lambda x: -x[5])
    w("hubungan_per_paper.csv", ["paper", "judul", "tahun", "jumlah_referensi", "dikutip_paper_korpus_lain",
                                 "jumlah_paper_terkait_(coupling)", "total_referensi_bersama", "paper_terkait_terkuat",
                                 "referensi_bersama_dgn_terkuat"], rows_pp)

    # ---- PERINGKAT JURNAL BERDASARKAN KO-SITASI ----
    rank_rows = []
    for v, s in vstr.most_common():
        mp = vpart[v].most_common(1)[0]
        rank_rows.append([len(rank_rows) + 1, vdisp[v], s, len(vpart[v]), vcount[v], vdisp[mp[0]], mp[1]])
    w("jurnal_peringkat_kosita.csv",
      ["peringkat", "jurnal", "total_kekuatan_kosita", "jumlah_jurnal_mitra", "dikutip_oleh_korpus",
       "mitra_terkuat", "kosita_dgn_mitra_terkuat"], rank_rows)
    w("kosita_jurnal.csv", ["jurnal_A", "jurnal_B", "jumlah_kosita"],
      [[vdisp[a], vdisp[b], c_] for (a, b), c_ in sorted(vpair.items(), key=lambda x: -x[1])[:5000]])

    # ---- 2 mitra ko-sitasi untuk target ----
    tie = {k: n.get("cited_by_count", 0) for k, n in nodes.items()}
    venue_target = None
    if args.target:
        t = args.target.strip().lower()
        targets = [k for k, n in nodes.items() if k == norm_doi(t) or t in (n.get("title") or "").lower()
                   or t == (n.get("venue") or "").lower()][:20]
        tn = re.sub(r"[^a-z0-9]+", " ", t).strip()
        venue_target = next((v for v in vcount if tn == v or tn in v), None)
    else:
        targets = [k for k, _ in sorted(indeg.items(), key=lambda x: -x[1])[:10]]
        venue_target = vstr.most_common(1)[0][0] if vstr else None
    rows2 = []
    for tk in targets:
        for rank, (pk, c_) in enumerate(top_partners(cocit, tk, args.mitra, tie), 1):
            rows2.append(["artikel", label(nodes, tk), rank, label(nodes, pk), nodes.get(pk, {}).get("venue", ""), c_])
    if venue_target:
        for rank, (pk, c_) in enumerate(top_partners(vpair, venue_target, args.mitra, vcount), 1):
            rows2.append(["jurnal", vdisp[venue_target], rank, vdisp[pk], vdisp[pk], c_])
    w("kosita_2mitra.csv", ["level", "target", "peringkat", "mitra_kosita", "jurnal_mitra", "jumlah_kosita"], rows2)

    # ---- graf lengkap untuk Gephi/VOSviewer ----
    FG = nx.DiGraph()
    for k, n in nodes.items():
        FG.add_node(k, label=short(n.get("title") or k, 60), year=n.get("year", ""), venue=n.get("venue", ""),
                    in_corpus=int(k in corpus), cited_in_corpus=indeg.get(k, 0), community=comm.get(k, -1))
    for c, p in papers.items():
        for r in p["refs"]:
            FG.add_edge(c, r)
    nx.write_graphml(FG, out / "graf_sitasi.graphml")
    nx.write_gexf(FG, out / "graf_sitasi.gexf")

    def tip(k):
        n = nodes.get(k, {})
        return f"{n.get('title', k)}\n{n.get('venue', '')} {n.get('year', '')}\ndikutip korpus: {indeg.get(k, 0)}"

    # ---- graf 1: sitasi (korpus -> referensi) ----
    top = [k for k, v in sorted(indeg.items(), key=lambda x: -x[1]) if v >= 2][: args.maks_node] \
        or [k for k, _ in sorted(indeg.items(), key=lambda x: -x[1])[: args.maks_node]]
    keep = set(top) | corpus
    nj = [{"id": k, "label": short(nodes[k]["title"] or k, 28), "title": tip(k),
           "value": 3 + 4 * indeg.get(k, 0), "color": "#e15759" if k in corpus else "#4e79a7"}
          for k in keep if k in nodes]
    ej = [{"from": c, "to": r} for c, p in papers.items() for r in p["refs"] if r in keep and c in keep]
    html_graph(out / "graf_sitasi.html", "Graf sitasi", nj, ej, True,
               "merah = artikel korpus, biru = referensi; ukuran = jumlah artikel korpus yang mengutip")

    # ---- graf 2: ko-sitasi referensi ----
    ck = set(sorted(CG.nodes, key=lambda k: -indeg.get(k, 0))[: args.maks_node])
    nj2 = [{"id": k, "label": short(nodes[k]["title"] or k, 28), "title": tip(k),
            "value": 3 + 4 * indeg.get(k, 0), "color": palette[comm.get(k, 0) % 10]} for k in ck if k in nodes]
    ej2 = [{"from": a, "to": b, "value": d["weight"], "title": f"ko-sitasi = {d['weight']}"}
           for a, b, d in CG.edges(data=True) if a in ck and b in ck]
    html_graph(out / "graf_kosita.html", "Graf ko-sitasi referensi", nj2, ej2, False,
               "garis tebal = sering dikutip bersama; warna = komunitas")

    # ---- graf 3: HUBUNGAN PAPER <-> PAPER (sitasi langsung, coupling, ko-sitasi) ----
    col = {"sitasi_langsung": "#e15759", "bibliographic_coupling": "#4e79a7", "ko_sitasi": "#59a14f"}
    relc = rel[: args.maks_edge]
    deg = Counter()
    for a, b, _, c_ in relc:
        deg[a] += c_
        deg[b] += c_
    nj3 = [{"id": k, "label": short(nodes[k]["title"] or k, 26), "title": tip(k), "value": 3 + deg[k],
            "color": "#f28e2b"} for k in deg if k in nodes]
    ej3 = [{"from": a, "to": b, "value": c_, "color": {"color": col[t]}, "arrows": "to" if t == "sitasi_langsung" else "",
            "title": f"{t} ({c_})"} for a, b, t, c_ in relc]
    html_graph(out / "graf_paper_paper.html", "Graf hubungan paper–paper", nj3, ej3, False,
               "merah = sitasi langsung, biru = bibliographic coupling (referensi sama), hijau = ko-sitasi")

    # ---- graf 4: JURNAL ko-sitasi ----
    topv = [v for v, _ in vstr.most_common(args.maks_jurnal)]
    sv = set(topv)
    nj4 = [{"id": v, "label": short(vdisp[v], 28), "title": f"{vdisp[v]}\ntotal ko-sitasi: {vstr[v]}",
            "value": 3 + vstr[v], "color": "#f28e2b"} for v in topv]
    ej4 = [{"from": a, "to": b, "value": c_, "title": f"ko-sitasi = {c_}"}
           for (a, b), c_ in vpair.items() if a in sv and b in sv and c_ >= 1]
    html_graph(out / "graf_jurnal.html", "Graf ko-sitasi jurnal", nj4, ej4, False,
               "ukuran simpul = total kekuatan ko-sitasi jurnal; garis tebal = sering dikutip bersama")

    # ---- gambar statis ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sub = CG.subgraph(ck)
        if sub.number_of_nodes():
            plt.figure(figsize=(13, 9))
            pos = nx.spring_layout(sub, seed=7, k=0.9)
            nx.draw_networkx_edges(sub, pos, alpha=.35, width=[0.6 + d["weight"] for *_, d in sub.edges(data=True)])
            nx.draw_networkx_nodes(sub, pos, node_size=[60 + 60 * indeg.get(k, 0) for k in sub],
                                   node_color=[palette[comm.get(k, 0) % 10] for k in sub])
            nx.draw_networkx_labels(sub, pos, {k: short(nodes[k]["title"] or k, 22) for k in sub}, font_size=6)
            plt.title("Graf ko-sitasi referensi"); plt.axis("off"); plt.tight_layout()
            plt.savefig(out / "graf_kosita.png", dpi=170); plt.close()
        if deg:
            PG = nx.Graph()
            for a, b, t, c_ in relc:
                PG.add_edge(a, b, t=t, weight=c_)
            plt.figure(figsize=(13, 9))
            pos = nx.spring_layout(PG, seed=3, k=0.8)
            for t, cc in col.items():
                es = [(a, b) for a, b, d in PG.edges(data=True) if d["t"] == t]
                if es:
                    nx.draw_networkx_edges(PG, pos, edgelist=es, edge_color=cc, alpha=.5, label=t,
                                           width=[0.5 + PG[a][b]["weight"] for a, b in es])
            nx.draw_networkx_nodes(PG, pos, node_size=[60 + 25 * deg[k] for k in PG], node_color="#f28e2b")
            nx.draw_networkx_labels(PG, pos, {k: short(nodes[k]["title"] or k, 20) for k in PG}, font_size=6)
            plt.legend(); plt.title("Graf hubungan paper–paper"); plt.axis("off"); plt.tight_layout()
            plt.savefig(out / "graf_paper_paper.png", dpi=170); plt.close()
        if rank_rows:
            r15 = rank_rows[:15][::-1]
            plt.figure(figsize=(10, 6))
            plt.barh([short(r[1], 38) for r in r15], [r[2] for r in r15], color="#4e79a7")
            plt.xlabel("Total kekuatan ko-sitasi"); plt.title("Jurnal dengan ko-sitasi tertinggi")
            plt.tight_layout(); plt.savefig(out / "jurnal_peringkat_kosita.png", dpi=170); plt.close()
    except Exception as e:
        log(f"Gambar PNG dilewati: {e}")

    # ---- ringkasan ----
    n_ref = sum(1 for p in papers.values() if p["refs"])
    tipe = Counter(t for _, _, t, _ in rel)
    lines = [f"Tanggal                                : {dt.date.today()}",
             f"Artikel korpus                         : {len(papers)}",
             f"Artikel dengan daftar referensi        : {n_ref}",
             f"Referensi unik                         : {len(nodes) - len(corpus & set(nodes)) if nodes else 0}",
             f"Sisi sitasi                            : {DG.number_of_edges()}",
             f"Pasangan ko-sitasi referensi (>= {args.min_kosita})    : {CG.number_of_edges()}",
             f"Relasi paper-paper                     : sitasi langsung {tipe['sitasi_langsung']}, "
             f"coupling {tipe['bibliographic_coupling']}, ko-sitasi {tipe['ko_sitasi']}",
             f"Jurnal unik di referensi               : {len(vcount)}",
             "", "JURNAL DENGAN KO-SITASI TERTINGGI (total kekuatan = jumlah artikel korpus yang mengutip jurnal ini",
             "bersama jurnal lain, dijumlah ke semua mitra) — lengkap: jurnal_peringkat_kosita.csv:"]
    for r in rank_rows[:10]:
        lines.append(f"  #{r[0]:<2} {r[2]:>4}  {r[1]}  (mitra terkuat: {r[5]}, {r[6]}x)")
    lines += ["", "10 referensi paling sering dikutip korpus:"]
    for k, v in sorted(indeg.items(), key=lambda x: -x[1])[:10]:
        lines.append(f"  {v:>3}x  {label(nodes, k)} — {nodes.get(k, {}).get('venue', '')}")
    lines += ["", f"{args.mitra} mitra ko-sitasi terkuat (lengkap: kosita_2mitra.csv):"]
    for r in rows2[: 3 * args.mitra]:
        lines.append(f"  [{r[0]}] {r[1]}  <->  #{r[2]} {r[3]}  (ko-sitasi {r[5]})")
    if CG.number_of_edges() == 0:
        lines += ["", f"CATATAN: tidak ada pasangan referensi dengan ko-sitasi >= {args.min_kosita}. "
                      "Korpus kecil -> coba --min-kosita 1."]
    (out / "ringkasan_graf.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("SELESAI\n" + "\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="Ekstrak referensi, graf sitasi, analisis ko-sitasi.")
    ap.add_argument("--csv", default="hasil_slr/hasil_gabungan.csv")
    ap.add_argument("--out", default="hasil_graf")
    ap.add_argument("--email", default="", help="email Anda (untuk OpenAlex/Crossref)")
    ap.add_argument("--tahap", nargs="+", default=["ambil", "analisis"], choices=["ambil", "analisis"])
    ap.add_argument("--target", default="", help="DOI, judul, atau nama jurnal yang dianalisis")
    ap.add_argument("--mitra", type=int, default=2, help="jumlah mitra ko-sitasi (bawaan 2)")
    ap.add_argument("--min-kosita", type=int, default=2, help="ambang minimal ko-sitasi (bawaan 2)")
    ap.add_argument("--maks-node", type=int, default=80, help="batas simpul pada gambar")
    ap.add_argument("--maks-edge", type=int, default=300, help="batas sisi pada graf paper-paper")
    ap.add_argument("--maks-jurnal", type=int, default=40, help="batas jurnal pada graf jurnal")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if "ambil" in args.tahap:
        if not args.email:
            sys.exit("Isi --email (dipakai OpenAlex/Crossref).")
        if not Path(args.csv).exists():
            sys.exit(f"{args.csv} tidak ditemukan. Jalankan slr_fetch.py dulu.")
        try:
            import requests  # noqa: F401
        except ImportError:
            sys.exit("pip install requests")
        tahap_ambil(args, out)
    if "analisis" in args.tahap:
        tahap_analisis(args, out)


if __name__ == "__main__":
    main()