# =============================================================================
# Mesin Bibliometrik untuk SLR Studio
# Mendukung:
#   - Input file jurnal (CSV Scopus/WoS/SLR, RIS, BibTeX, JSON referensi)
#   - Deduplikasi (DOI -> judul dinormalisasi) untuk alur PRISMA
#   - Pengambilan referensi opsional via OpenAlex API (berdasarkan DOI)
#   - 5 relasi PPT: Sitasi langsung, Ko-sitasi, Kopling bibliografis,
#                   Ko-kata kunci (penyatuan sinonim + rata-rata tahun), Ko-penulisan
#   - Metrik jaringan (Degree, Weighted Degree, Betweenness, Modularity, Density)
#   - Deteksi klaster Louvain & uji sensitivitas ambang (k, w, s)
# =============================================================================
import hashlib
import io
import json
import re
import textwrap
import zipfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import networkx as nx
import pandas as pd
import requests


# ------------------------------------------------------------------ normalisasi --
def norm_doi(d):
    if not isinstance(d, str):
        return ""
    d = d.strip().lower()
    d = re.sub(r"^https?://(dx\.)?doi\.org/", "", d)
    return d.strip()


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", " ", str(t or "").lower()).strip()


def norm_venue(v):
    return re.sub(r"[^a-z0-9]+", " ", str(v or "").lower()).strip()


def paper_key(doi, title):
    d = norm_doi(doi)
    if d:
        return d
    nt = norm_title(title)
    if not nt:
        return ""
    return "judul:" + hashlib.md5(nt.encode("utf-8")).hexdigest()[:10]


def _pick_col(cols, candidates):
    low = {c.strip().lower(): c for c in cols}
    for cand in candidates:
        if cand in low:
            return low[cand]
    for cand in candidates:
        for lc, orig in low.items():
            if cand in lc:
                return orig
    return None


# ------------------------------------------------------------------ parser file --
def parse_ris(text):
    rows = []
    cur = defaultdict(list)
    for raw in text.splitlines():
        line = raw.rstrip("\r\n")
        m = re.match(r"^([A-Z0-9]{2})\s{1,2}-\s?(.*)$", line)
        if m:
            tag, val = m.group(1), m.group(2).strip()
            if tag == "ER":
                if cur:
                    rows.append(cur)
                    cur = defaultdict(list)
            else:
                cur[tag].append(val)
    if cur:
        rows.append(cur)

    recs = []
    for r in rows:
        title = (r.get("TI") or r.get("T1") or [""])[0]
        abstract = " ".join(r.get("AB") or r.get("N2") or [])
        authors = "; ".join(r.get("AU") or r.get("A1") or [])
        year_raw = (r.get("PY") or r.get("Y1") or r.get("DA") or [""])[0]
        ym = re.search(r"(19|20)\d{2}", str(year_raw))
        year = int(ym.group(0)) if ym else None
        journal = (r.get("JO") or r.get("JF") or r.get("T2") or r.get("JA") or [""])[0]
        doi = norm_doi((r.get("DO") or [""])[0])
        keywords = "; ".join(r.get("KW") or [])
        if title:
            recs.append({
                "source": "RIS Upload",
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "year": year,
                "journal": journal,
                "doi": doi,
                "keywords": keywords,
                "references_raw": "",
            })
    return pd.DataFrame(recs)


def parse_bibtex(text):
    entries = re.split(r"(?=@\w+\s*\{)", text)
    recs = []
    for ent in entries:
        ent = ent.strip()
        if not ent.startswith("@"):
            continue
        fields = {}
        for m in re.finditer(r"(\w+)\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\"[^\"]*\"|\d+)", ent, flags=re.S):
            k = m.group(1).lower()
            v = m.group(2).strip()
            if (v.startswith("{") and v.endswith("}")) or (v.startswith('"') and v.endswith('"')):
                v = v[1:-1]
            fields[k] = re.sub(r"\s+", " ", v).strip()
        title = fields.get("title", "")
        if not title:
            continue
        ym = re.search(r"(19|20)\d{2}", fields.get("year", ""))
        authors = re.sub(r"\s+and\s+", "; ", fields.get("author", ""), flags=re.I)
        recs.append({
            "source": "BibTeX Upload",
            "title": title,
            "abstract": fields.get("abstract", ""),
            "authors": authors,
            "year": int(ym.group(0)) if ym else None,
            "journal": fields.get("journal") or fields.get("booktitle") or "",
            "doi": norm_doi(fields.get("doi", "")),
            "keywords": fields.get("keywords", ""),
            "references_raw": "",
        })
    return pd.DataFrame(recs)


def parse_csv_bytes(raw_bytes):
    df_raw = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df_raw = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
            break
        except Exception:
            continue
    if df_raw is None or df_raw.empty:
        return pd.DataFrame()

    cols = list(df_raw.columns)
    c_title = _pick_col(cols, ["title", "judul", "document title", "article title", "ti"])
    c_abs = _pick_col(cols, ["abstract", "abstrak", "ab"])
    c_auth = _pick_col(cols, ["author full names", "authors", "author", "penulis", "au"])
    c_year = _pick_col(cols, ["year", "tahun", "publication year", "py"])
    c_jour = _pick_col(cols, ["source title", "journal", "venue", "jurnal", "publication name", "source", "so"])
    c_doi = _pick_col(cols, ["doi", "di"])
    c_kw1 = _pick_col(cols, ["author keywords", "keywords", "kata kunci", "de"])
    c_kw2 = _pick_col(cols, ["index keywords", "keywords plus"])
    c_ref = _pick_col(cols, ["references", "cited references", "daftar referensi", "cr"])
    c_src = _pick_col(cols, ["source", "database"])

    def col_series(c):
        return df_raw[c].fillna("").astype(str) if c else pd.Series([""] * len(df_raw))

    kw = col_series(c_kw1)
    if c_kw2 and c_kw2 != c_kw1:
        kw2 = col_series(c_kw2)
        kw = ["; ".join(x for x in (a.strip(), b.strip()) if x) for a, b in zip(kw, kw2)]

    years = pd.to_numeric(df_raw[c_year], errors="coerce") if c_year else pd.Series([None] * len(df_raw))
    out = pd.DataFrame({
        "source": col_series(c_src) if (c_src and c_src != c_jour) else "CSV Upload",
        "title": col_series(c_title).str.strip(),
        "abstract": col_series(c_abs).str.strip(),
        "authors": col_series(c_auth).str.strip(),
        "year": years,
        "journal": col_series(c_jour).str.strip(),
        "doi": col_series(c_doi).map(norm_doi),
        "keywords": kw,
        "references_raw": col_series(c_ref).str.strip(),
    })
    out = out[out["title"] != ""].reset_index(drop=True)
    return out


def deduplicate_corpus(df):
    """Hapus duplikat berdasarkan DOI lalu judul yang dinormalisasi (Slide 12)."""
    total_raw = len(df)
    seen_doi, seen_title = set(), set()
    keep = []
    for idx, r in df.iterrows():
        d = norm_doi(r.get("doi", ""))
        nt = norm_title(r.get("title", ""))
        if d and d in seen_doi:
            continue
        if nt and nt in seen_title:
            continue
        if d:
            seen_doi.add(d)
        if nt:
            seen_title.add(nt)
        keep.append(idx)
    clean = df.loc[keep].reset_index(drop=True)
    stats = {
        "total_mentah": total_raw,
        "duplikat_dihapus": total_raw - len(clean),
        "total_unik": len(clean),
    }
    return clean, stats


def parse_scopus_references(df):
    """Bangun struktur `mentah` (papers + nodes) dari kolom `References` CSV Scopus bila tersedia."""
    papers, nodes = {}, {}
    has_any_ref = False
    for _, r in df.iterrows():
        pk = paper_key(r.get("doi", ""), r.get("title", ""))
        if not pk:
            continue
        yr = "" if pd.isna(r.get("year")) else str(int(r["year"]))
        venue = str(r.get("journal", "") or "").strip()
        title = str(r.get("title", "") or "").strip()
        doi = norm_doi(r.get("doi", ""))
        nodes[pk] = {"title": title, "year": yr, "venue": venue, "doi": doi, "cited_by_count": 0}

        raw_refs = str(r.get("references_raw", "") or "").strip()
        ref_keys = []
        if raw_refs:
            for item in raw_refs.split(";"):
                item = item.strip()
                if len(item) < 10:
                    continue
                has_any_ref = True
                dm = re.search(r"10\.\d{4,9}/[-._;()/:a-zA-Z0-9]+", item)
                ym = re.search(r"\((\d{4})\)", item) or re.search(r"\b(19\d{2}|20\d{2})\b", item)
                ry = ym.group(1) if ym else ""
                parts = [p.strip() for p in item.split(",") if p.strip()]
                rtitle = parts[1] if len(parts) > 1 else item[:100]
                rvenue = parts[2] if len(parts) > 2 else ""
                rk = norm_doi(dm.group(0)) if dm else ("ref:" + hashlib.md5(norm_title(item[:120]).encode("utf-8")).hexdigest()[:10])
                if rk not in ref_keys and rk != pk:
                    ref_keys.append(rk)
                if rk not in nodes:
                    nodes[rk] = {
                        "title": rtitle[:180],
                        "year": ry,
                        "venue": rvenue[:120],
                        "doi": norm_doi(dm.group(0)) if dm else "",
                        "cited_by_count": 0,
                    }
        papers[pk] = {
            "title": title,
            "year": yr,
            "venue": venue,
            "doi": doi,
            "refs": ref_keys,
            "sumber_ref": "CSV References" if ref_keys else "tidak ada",
        }
    return {"papers": papers, "nodes": nodes} if has_any_ref else {"papers": papers, "nodes": nodes}


def parse_uploaded_file(name, raw_bytes):
    """Kembalikan (df_unik, mentah_dict, stats_dedup, format_label)."""
    low = name.lower()
    if low.endswith(".json"):
        data = json.loads(raw_bytes.decode("utf-8"))
        if "papers" in data and "nodes" in data:
            recs = []
            for pk, p in data["papers"].items():
                ym = re.search(r"(19|20)\d{2}", str(p.get("year", "")))
                recs.append({
                    "source": "JSON Upload",
                    "title": p.get("title", pk),
                    "abstract": p.get("abstract", ""),
                    "authors": p.get("authors", ""),
                    "year": int(ym.group(0)) if ym else None,
                    "journal": p.get("venue", ""),
                    "doi": norm_doi(p.get("doi", "")),
                    "keywords": p.get("keywords", ""),
                    "references_raw": "",
                })
            df_clean, stats = deduplicate_corpus(pd.DataFrame(recs))
            return df_clean, data, stats, "JSON Referensi"
        return pd.DataFrame(), {"papers": {}, "nodes": {}}, {"total_mentah": 0, "duplikat_dihapus": 0, "total_unik": 0}, "JSON tidak dikenal"

    if low.endswith(".ris"):
        df_raw = parse_ris(raw_bytes.decode("utf-8", errors="replace"))
        fmt = "RIS"
    elif low.endswith(".bib"):
        df_raw = parse_bibtex(raw_bytes.decode("utf-8", errors="replace"))
        fmt = "BibTeX"
    else:
        df_raw = parse_csv_bytes(raw_bytes)
        fmt = "CSV"

    if df_raw.empty:
        return df_raw, {"papers": {}, "nodes": {}}, {"total_mentah": 0, "duplikat_dihapus": 0, "total_unik": 0}, fmt

    df_clean, stats = deduplicate_corpus(df_raw)
    mentah_dict = parse_scopus_references(df_clean)
    return df_clean, mentah_dict, stats, fmt


# ----------------------------------------------------------- OpenAlex API fetch --
def fetch_openalex_references(df, progress_cb=None, max_papers=60):
    """Ambil daftar referensi + metadata referensi dari OpenAlex API berdasarkan DOI."""
    sess = requests.Session()
    sess.headers.update({"User-Agent": "SLRStudioBibliometrik/1.0 (mailto:research@example.org)"})
    papers, nodes = {}, {}
    oa_to_refids = {}
    all_ref_oa_ids = set()

    rows = df.head(max_papers).to_dict("records")
    total = max(len(rows), 1)
    for i, r in enumerate(rows, 1):
        doi = norm_doi(r.get("doi", ""))
        title = str(r.get("title", "") or "").strip()
        pk = paper_key(doi, title)
        yr = "" if pd.isna(r.get("year")) else str(int(r["year"]))
        venue = str(r.get("journal", "") or "").strip()
        nodes[pk] = {"title": title, "year": yr, "venue": venue, "doi": doi, "cited_by_count": 0}
        papers[pk] = {"title": title, "year": yr, "venue": venue, "doi": doi, "refs": [], "sumber_ref": "tanpa DOI"}

        if progress_cb:
            progress_cb(i / (total * 1.4), f"Mengambil referensi OpenAlex ({i}/{len(rows)}): {title[:55]}")
        if not doi:
            continue
        try:
            resp = sess.get(f"https://api.openalex.org/works/https://doi.org/{doi}", timeout=12)
            if resp.status_code == 200:
                w = resp.json()
                ref_urls = w.get("referenced_works") or []
                ref_ids = [u.rsplit("/", 1)[-1] for u in ref_urls if isinstance(u, str)]
                oa_to_refids[pk] = ref_ids
                all_ref_oa_ids.update(ref_ids)
                papers[pk]["sumber_ref"] = "OpenAlex" if ref_ids else "OpenAlex (0 ref)"
                if not venue:
                    src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
                    papers[pk]["venue"] = src
                    nodes[pk]["venue"] = src
        except requests.RequestException:
            papers[pk]["sumber_ref"] = "gagal koneksi"

    # Batch ambil metadata referensi (50 ID per request)
    id_list = sorted(all_ref_oa_ids)
    meta_map = {}
    batches = [id_list[j:j + 50] for j in range(0, len(id_list), 50)]
    for b_idx, batch in enumerate(batches, 1):
        if progress_cb:
            frac = 0.72 + 0.28 * (b_idx / max(len(batches), 1))
            progress_cb(min(frac, 0.99), f"Melengkapi metadata referensi (batch {b_idx}/{len(batches)})…")
        try:
            flt = "|".join(batch)
            resp = sess.get(
                "https://api.openalex.org/works",
                params={"filter": f"openalex:{flt}", "per-page": 50,
                        "select": "id,doi,display_name,publication_year,cited_by_count,primary_location"},
                timeout=15,
            )
            if resp.status_code == 200:
                for w in resp.json().get("results", []):
                    oid = (w.get("id") or "").rsplit("/", 1)[-1]
                    rdoi = norm_doi(w.get("doi") or "")
                    rk = rdoi or oid
                    vname = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
                    meta_map[oid] = rk
                    if rk not in nodes:
                        nodes[rk] = {
                            "title": w.get("display_name") or rk,
                            "year": str(w.get("publication_year") or ""),
                            "venue": vname,
                            "doi": rdoi,
                            "cited_by_count": w.get("cited_by_count") or 0,
                        }
        except requests.RequestException:
            continue

    for pk, ref_ids in oa_to_refids.items():
        mapped = []
        for oid in ref_ids:
            rk = meta_map.get(oid, oid)
            if rk != pk and rk not in mapped:
                mapped.append(rk)
            if rk not in nodes:
                nodes[rk] = {"title": rk, "year": "", "venue": "", "doi": "", "cited_by_count": 0}
        papers[pk]["refs"] = mapped

    return {"papers": papers, "nodes": nodes}


def pagerank_pure(G, damping=0.85, weight="weight", max_iter=100, tol=1e-8):
    """PageRank power iteration murni Python (tanpa dependensi scipy; mendukung Graph & DiGraph)."""
    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return {}
    if G.number_of_edges() == 0:
        return {v: 1.0 / n for v in nodes}

    idx = {v: i for i, v in enumerate(nodes)}
    directed = G.is_directed()
    edges = []
    out_w = [0.0] * n
    for u, v, d in G.edges(data=True):
        w = float(d.get(weight, 1.0)) if weight else 1.0
        if w <= 0:
            continue
        iu, iv = idx[u], idx[v]
        edges.append((iu, iv, w))
        out_w[iu] += w
        if not directed and iu != iv:
            edges.append((iv, iu, w))
            out_w[iv] += w

    pr = [1.0 / n] * n
    for _ in range(max_iter):
        dangling = sum(pr[i] for i in range(n) if out_w[i] == 0.0)
        base = (1.0 - damping) / n + damping * dangling / n
        nxt = [base] * n
        for iu, iv, w in edges:
            nxt[iv] += damping * pr[iu] * w / out_w[iu]
        err = sum(abs(a - b) for a, b in zip(nxt, pr))
        pr = nxt
        if err < tol:
            break
    return {nodes[i]: pr[i] for i in range(n)}


# --------------------------------------------------------- turunan tabel graf ----
def build_tables_from_mentah(mentah_dict):
    """Hitung ulang NODES, REL, PP, KP, K2, JR secara dinamis dari `mentah_dict`."""
    papers = mentah_dict.get("papers", {})
    nodes_meta = mentah_dict.get("nodes", {})
    corpus_keys = set(papers.keys())

    # 1. Hitung sitasi oleh korpus & graf sitasi
    cit_count = Counter()
    G_cit = nx.DiGraph()
    for pk, p in papers.items():
        G_cit.add_node(pk)
        for r in p.get("refs", []):
            cit_count[r] += 1
            G_cit.add_edge(pk, r)

    pr = pagerank_pure(G_cit, weight=None) if G_cit.number_of_nodes() else {}

    # 2. Ko-sitasi referensi
    ref_co = Counter()
    ref_co_by = defaultdict(list)
    for pk, p in papers.items():
        refs = sorted(set(p.get("refs", [])))
        ptitle = p.get("title", pk)[:40]
        for a, b in combinations(refs, 2):
            ref_co[(a, b)] += 1
            if len(ref_co_by[(a, b)]) < 5:
                ref_co_by[(a, b)].append(ptitle)

    # Komunitas ko-sitasi referensi (bobot >= 2)
    G_co = nx.Graph()
    for (a, b), w in ref_co.items():
        if w >= 2:
            G_co.add_edge(a, b, weight=w)
    comm_map = {}
    if G_co.number_of_nodes() > 0:
        for cid, comp in enumerate(nx.community.louvain_communities(G_co, weight="weight", seed=42), 1):
            for n in comp:
                comm_map[n] = cid

    node_rows = []
    all_keys = set(nodes_meta.keys()) | corpus_keys | set(cit_count.keys())
    for k in all_keys:
        meta = nodes_meta.get(k) or papers.get(k) or {}
        node_rows.append({
            "key": k,
            "doi": meta.get("doi", ""),
            "judul": meta.get("title", k),
            "tahun": meta.get("year", ""),
            "jurnal": meta.get("venue", ""),
            "di_korpus": k in corpus_keys,
            "dikutip_oleh_korpus": cit_count.get(k, 0),
            "pagerank": round(pr.get(k, 0.0), 6),
            "komunitas_kosita": comm_map.get(k, ""),
            "cited_by_count_global": meta.get("cited_by_count", 0),
        })
    NODES = pd.DataFrame(node_rows) if node_rows else pd.DataFrame(
        columns=["key", "doi", "judul", "tahun", "jurnal", "di_korpus", "dikutip_oleh_korpus", "pagerank", "komunitas_kosita", "cited_by_count_global"]
    )

    # 3. Relasi paper-paper (sitasi langsung + bibliographic coupling + ko-sitasi antar korpus)
    rel_rows = []
    # Sitasi langsung
    for pk, p in papers.items():
        for r in p.get("refs", []):
            if r in corpus_keys and r != pk:
                rel_rows.append({
                    "paper_1": pk, "paper_2": r, "jenis_relasi": "sitasi_langsung", "bobot": 1,
                    "judul_1": p.get("title", pk), "judul_2": (papers.get(r) or {}).get("title", r),
                })
    # Bibliographic coupling
    pkeys = sorted(corpus_keys)
    ref_sets = {pk: set(papers[pk].get("refs", [])) for pk in pkeys}
    coup_deg = Counter()
    for a, b in combinations(pkeys, 2):
        shared = len(ref_sets[a] & ref_sets[b])
        if shared >= 1:
            coup_deg[a] += 1
            coup_deg[b] += 1
            rel_rows.append({
                "paper_1": a, "paper_2": b, "jenis_relasi": "bibliographic_coupling", "bobot": shared,
                "judul_1": papers[a].get("title", a), "judul_2": papers[b].get("title", b),
            })
    # Ko-sitasi antar paper korpus
    for (a, b), w in ref_co.items():
        if a in corpus_keys and b in corpus_keys:
            rel_rows.append({
                "paper_1": a, "paper_2": b, "jenis_relasi": "ko_sitasi", "bobot": w,
                "judul_1": papers[a].get("title", a), "judul_2": papers[b].get("title", b),
            })
    REL = pd.DataFrame(rel_rows) if rel_rows else pd.DataFrame(
        columns=["paper_1", "paper_2", "jenis_relasi", "bobot", "judul_1", "judul_2"]
    )

    # 4. Hubungan per paper (PP)
    pp_rows = []
    for pk, p in papers.items():
        yr_num = pd.to_numeric(p.get("year", ""), errors="coerce")
        pp_rows.append({
            "paper": pk,
            "judul": p.get("title", pk),
            "tahun": int(yr_num) if pd.notna(yr_num) else 0,
            "jumlah_referensi": len(p.get("refs", [])),
            "jumlah_paper_terkait_(coupling)": coup_deg.get(pk, 0),
            "dikutip_paper_korpus_lain": cit_count.get(pk, 0),
        })
    PP = pd.DataFrame(pp_rows) if pp_rows else pd.DataFrame(
        columns=["paper", "judul", "tahun", "jumlah_referensi", "jumlah_paper_terkait_(coupling)", "dikutip_paper_korpus_lain"]
    )

    # 5. Pasangan ko-sitasi referensi (KP) & 2 mitra (K2)
    kp_rows = []
    ref_part = defaultdict(Counter)
    for (a, b), w in ref_co.most_common(500):
        ja = (nodes_meta.get(a) or {}).get("title", a)
        jb = (nodes_meta.get(b) or {}).get("title", b)
        ref_part[ja][jb] = w
        ref_part[jb][ja] = w
        kp_rows.append({
            "jumlah_kosita": w, "judul_A": ja, "judul_B": jb,
            "dikutip_bersama_oleh": "; ".join(ref_co_by[(a, b)]),
        })
    KP = pd.DataFrame(kp_rows) if kp_rows else pd.DataFrame(
        columns=["jumlah_kosita", "judul_A", "judul_B", "dikutip_bersama_oleh"]
    )
    k2_rows = []
    for t, c in sorted(ref_part.items(), key=lambda x: -sum(x[1].values()))[:100]:
        top2 = c.most_common(2)
        k2_rows.append({
            "target": t,
            "mitra_1": top2[0][0] if len(top2) > 0 else "",
            "kosita_1": top2[0][1] if len(top2) > 0 else 0,
            "mitra_2": top2[1][0] if len(top2) > 1 else "",
            "kosita_2": top2[1][1] if len(top2) > 1 else 0,
        })
    K2 = pd.DataFrame(k2_rows)

    # 6. Peringkat ko-sitasi jurnal (JR)
    disp, pair, cnt = {}, Counter(), Counter()
    for _, p in papers.items():
        vs = set()
        for r in p.get("refs", []):
            v = (nodes_meta.get(r) or {}).get("venue") or ""
            kv = norm_venue(v)
            if kv:
                disp.setdefault(kv, v.strip())
                vs.add(kv)
                cnt[kv] += 1
        for a, b in combinations(sorted(vs), 2):
            pair[(a, b)] += 1
    strength, part = Counter(), defaultdict(Counter)
    for (a, b), w in pair.items():
        strength[a] += w
        strength[b] += w
        part[a][b] = w
        part[b][a] = w
    jr_rows = [{
        "jurnal": disp[k],
        "total_kekuatan_kosita": s,
        "jumlah_jurnal_mitra": len(part[k]),
        "dikutip_korpus": cnt[k],
    } for k, s in strength.most_common()]
    JR = pd.DataFrame(jr_rows) if jr_rows else pd.DataFrame(
        columns=["jurnal", "total_kekuatan_kosita", "jumlah_jurnal_mitra", "dikutip_korpus"]
    )
    return NODES, REL, PP, KP, K2, JR


# ---------------------------------------------- Relasi 4: Ko-kata kunci (PPT) ----
DEFAULT_SYNONYMS = """bi-lstm = bilstm
bidirectional lstm = bilstm
bidirectional long short-term memory = bilstm
convolutional neural network = cnn
convolutional neural networks = cnn
multilabel = multi-label
multi label = multi-label
indobert-base-p1 = indobert
indobert lite = indobert
indobertweet = indobert
multilingual bert = mbert
tweets = twitter
tweet = twitter
toxic comments = toxic comment
toxic speech = toxic comment
toxicity = toxic comment
hate tweets = hate speech
large language models = llm
large language model = llm
llms = llm
natural language processing = nlp
long short-term memory = lstm
support vector machine = svm
tfidf = tf-idf
cyber-bullying = cyberbullying"""

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has", "had",
    "using", "used", "use", "based", "into", "their", "they", "them", "these", "those", "which", "such",
    "also", "can", "been", "more", "most", "other", "than", "then", "when", "where", "while", "both",
    "each", "between", "through", "over", "under", "about", "after", "before", "into", "onto", "within",
    "without", "however", "therefore", "moreover", "although", "because", "since", "during", "among",
    "study", "paper", "research", "approach", "method", "methods", "model", "models", "results", "result",
    "data", "dataset", "datasets", "performance", "proposed", "experiment", "experiments", "evaluation",
    "analysis", "system", "systems", "work", "works", "task", "tasks", "problem", "problems", "different",
    "various", "multiple", "several", "many", "some", "high", "best", "better", "good", "new", "two",
    "three", "one", "first", "second", "show", "shows", "shown", "achieve", "achieved", "achieves",
    "accuracy", "score", "f1", "precision", "recall", "classification", "detection", "text", "content",
    "comment", "comments", "post", "posts", "user", "users", "online", "platform", "platforms", "language",
    "languages", "word", "words", "sentence", "sentences", "feature", "features", "label", "labels",
    "class", "classes", "category", "categories", "type", "types", "level", "levels", "training", "test",
    "dan", "yang", "dari", "pada", "untuk", "dengan", "dalam", "atau", "ini", "itu", "oleh", "sebagai",
    "adalah", "akan", "dapat", "telah", "juga", "tidak", "lebih", "saat", "secara", "terhadap", "bahwa",
}

PHRASE_PATTERNS = [
    "hate speech", "multi-label", "multilabel", "multi label", "deep learning", "machine learning",
    "social media", "toxic comment", "toxic comments", "toxic speech", "abusive language",
    "abusive words", "offensive language", "offensive content", "natural language processing",
    "sentiment analysis", "cyberbullying", "cyber-bullying", "sarcasm", "irony", "hostility",
    "indobert", "indobertweet", "indoroberta", "mbert", "indicbert", "roberta", "xlnet", "bert",
    "bi-lstm", "bilstm", "bidirectional lstm", "bidirectional long short-term memory", "lstm",
    "convolutional neural network", "convolutional neural networks", "cnn", "rnn", "gru",
    "random forest", "naive bayes", "logistic regression", "support vector machine", "svm",
    "classifier chain", "binary relevance", "label powerset", "tf-idf", "tfidf", "word2vec",
    "fasttext", "glove", "word embedding", "feature extraction", "transfer learning",
    "ensemble learning", "ensemble", "hybrid", "transformer", "transformers", "attention",
    "explainable ai", "lime", "shap", "large language model", "large language models", "llm", "chatgpt", "gpt",
    "twitter", "tiktok", "youtube", "instagram", "facebook", "indonesian", "arabic", "hindi",
    "bengali", "bangla", "english", "portuguese", "multilingual", "low-resource", "class imbalance",
    "data augmentation", "grid search", "hyperparameter", "lexicon", "lexical", "emoji", "stance",
    "emotion", "pre-trained", "fine-tuned", "neural network", "stacking",
]


def parse_synonym_map(text):
    mp = {}
    for line in (text or "").splitlines():
        if "=" in line:
            left, right = line.split("=", 1)
            l, r = left.strip().lower(), right.strip().lower()
            if l and r:
                mp[l] = r
    return mp


def build_keyword_network(df, min_occ=3, min_co=2, synonym_text=DEFAULT_SYNONYMS, source_mode="auto"):
    """Bangun graf ko-kata kunci + rata-rata tahun terbit + klaster Louvain (Slide 8, 19, 22)."""
    syn = parse_synonym_map(synonym_text)
    has_kw_col = "keywords" in df.columns and (df["keywords"].fillna("").astype(str).str.strip() != "").mean() >= 0.2
    use_kw_col = (source_mode == "keywords") or (source_mode == "auto" and has_kw_col)

    doc_kws = []
    kw_counts = Counter()
    kw_years = defaultdict(list)

    for _, r in df.iterrows():
        yr = pd.to_numeric(r.get("year", None), errors="coerce")
        terms = set()
        if use_kw_col:
            raw = str(r.get("keywords", "") or "")
            for tok in re.split(r"[;,|\n]+", raw):
                t = re.sub(r"\s+", " ", tok.strip().lower())
                t = syn.get(t, t)
                if len(t) >= 2:
                    terms.add(t)
        else:
            txt = f"{r.get('title', '')} {r.get('abstract', '')}".lower()
            for ph in PHRASE_PATTERNS:
                if re.search(r"\b" + re.escape(ph) + r"\b", txt):
                    t = syn.get(ph, ph)
                    terms.add(t)
            # Tambah token bermakna bila dokumen tidak menangkap banyak frasa
            if len(terms) < 3:
                for tok in re.findall(r"[a-z][a-z0-9-]{2,}", txt):
                    if tok not in STOPWORDS and not tok.isdigit():
                        t = syn.get(tok, tok)
                        terms.add(t)
        doc_kws.append(sorted(terms))
        for t in terms:
            kw_counts[t] += 1
            if pd.notna(yr):
                kw_years[t].append(int(yr))

    keep = {k for k, c in kw_counts.items() if c >= min_occ}
    pair_counts = Counter()
    for terms in doc_kws:
        filt = [t for t in terms if t in keep]
        for a, b in combinations(filt, 2):
            pair_counts[(a, b)] += 1

    G = nx.Graph()
    for k in sorted(keep):
        yrs = kw_years.get(k, [])
        avg_yr = round(sum(yrs) / len(yrs), 2) if yrs else None
        G.add_node(k, freq=kw_counts[k], avg_year=avg_yr)
    for (a, b), w in pair_counts.items():
        if w >= min_co:
            G.add_edge(a, b, weight=w)

    # Hapus node terisolasi hanya jika ada edge
    if G.number_of_edges() > 0:
        G.remove_nodes_from(list(nx.isolates(G)))

    kw_rows = [{
        "kata_kunci": k,
        "frekuensi": kw_counts[k],
        "rata_tahun": round(sum(kw_years[k]) / len(kw_years[k]), 2) if kw_years[k] else None,
    } for k, _ in kw_counts.most_common()]
    pair_rows = [{"kata_A": a, "kata_B": b, "ko_kemunculan": w}
                 for (a, b), w in pair_counts.most_common(500) if w >= min_co]

    mode_used = "Kolom Keywords" if use_kw_col else "Ekstraksi Istilah Judul & Abstrak"
    return G, pd.DataFrame(kw_rows), pd.DataFrame(pair_rows), mode_used


# ---------------------------------------------- Relasi 5: Ko-penulisan (PPT) -----
def split_authors(raw):
    s = str(raw or "").strip()
    if not s:
        return []
    if ";" in s:
        parts = s.split(";")
    elif " and " in s.lower():
        parts = re.split(r"\s+and\s+", s, flags=re.I)
    elif re.search(r"\.,\s*", s):
        # Format Scopus: "Smith J., Doe A."
        parts = re.split(r"(?<=\.)\s*,\s*", s)
    else:
        parts = [s]
    cleaned = []
    for p in parts:
        p = re.sub(r"\s+", " ", p).strip(" ,.;")
        if p and p.lower() not in ("nan", "none"):
            cleaned.append(p)
    return cleaned


def build_coauthorship_network(df, min_papers=1, min_collab=1):
    """Bangun statistik penulis produktif & graf ko-penulisan (Slide 9, 15, 19)."""
    author_counts = Counter()
    collab = Counter()
    multi_author_docs = 0

    for _, r in df.iterrows():
        auths = sorted(set(split_authors(r.get("authors", ""))))
        if len(auths) >= 2:
            multi_author_docs += 1
        for a in auths:
            author_counts[a] += 1
        for a, b in combinations(auths, 2):
            collab[(a, b)] += 1

    keep = {a for a, c in author_counts.items() if c >= min_papers}
    G = nx.Graph()
    for a in keep:
        G.add_node(a, papers=author_counts[a])
    for (a, b), w in collab.items():
        if a in keep and b in keep and w >= min_collab:
            G.add_edge(a, b, weight=w)

    df_auth = pd.DataFrame([{"penulis": a, "jumlah_paper": c} for a, c in author_counts.most_common()])
    df_pairs = pd.DataFrame([{"penulis_A": a, "penulis_B": b, "paper_bersama": w}
                             for (a, b), w in collab.most_common(500) if w >= min_collab])
    return G, df_auth, df_pairs, multi_author_docs


# ------------------------------ Metrik Jaringan & Klaster Louvain (Slide 20-22) --
def build_graph_for_metrics(graph_type, mentah_dict, df, k_min=2, w_min=2, s_min=2, kw_min=3,
                            exclude_venues=(), synonym_text=DEFAULT_SYNONYMS):
    """Bangun graf berbobot tak berarah sesuai ambang k, w, s untuk analisis metrik & klaster Louvain."""
    papers = mentah_dict.get("papers", {})
    nodes_meta = mentah_dict.get("nodes", {})

    if graph_type == "Ko-sitasi Referensi":
        cit = Counter()
        pair = Counter()
        for _, p in papers.items():
            refs = sorted(set(p.get("refs", [])))
            for r in refs:
                cit[r] += 1
            for a, b in combinations(refs, 2):
                pair[(a, b)] += 1
        keep = {r for r, c in cit.items() if c >= k_min}
        G = nx.Graph()
        for (a, b), w in pair.items():
            if a in keep and b in keep and w >= w_min:
                G.add_edge(a, b, weight=w)
        for n in G.nodes():
            m = nodes_meta.get(n) or {}
            G.nodes[n]["label"] = m.get("title", n)
            G.nodes[n]["tahun"] = m.get("year", "")
            G.nodes[n]["venue"] = m.get("venue", "")
            G.nodes[n]["freq"] = cit[n]
        return G

    if graph_type == "Kopling Bibliografis (Paper–Paper)":
        pkeys = sorted(papers.keys())
        rsets = {pk: set(papers[pk].get("refs", [])) for pk in pkeys}
        G = nx.Graph()
        for a, b in combinations(pkeys, 2):
            shared = len(rsets[a] & rsets[b])
            if shared >= s_min:
                G.add_edge(a, b, weight=shared)
        for n in G.nodes():
            p = papers.get(n) or {}
            G.nodes[n]["label"] = p.get("title", n)
            G.nodes[n]["tahun"] = p.get("year", "")
            G.nodes[n]["venue"] = p.get("venue", "")
            G.nodes[n]["freq"] = len(p.get("refs", []))
        return G

    if graph_type == "Ko-sitasi Jurnal":
        ex = {norm_venue(e) for e in exclude_venues}
        disp, pair, cnt = {}, Counter(), Counter()
        for _, p in papers.items():
            vs = set()
            for r in p.get("refs", []):
                v = (nodes_meta.get(r) or {}).get("venue") or ""
                kv = norm_venue(v)
                if kv and kv not in ex:
                    disp.setdefault(kv, v.strip())
                    vs.add(kv)
                    cnt[kv] += 1
            for a, b in combinations(sorted(vs), 2):
                pair[(a, b)] += 1
        G = nx.Graph()
        for (a, b), w in pair.items():
            if w >= w_min:
                G.add_edge(disp[a], disp[b], weight=w)
        for n in G.nodes():
            G.nodes[n]["label"] = n
            G.nodes[n]["tahun"] = ""
            G.nodes[n]["venue"] = n
            G.nodes[n]["freq"] = cnt[norm_venue(n)]
        return G

    # Default: Ko-kata Kunci
    G_kw, _, _, _ = build_keyword_network(df, min_occ=kw_min, min_co=w_min, synonym_text=synonym_text)
    for n in G_kw.nodes():
        G_kw.nodes[n]["label"] = n
        G_kw.nodes[n]["tahun"] = G_kw.nodes[n].get("avg_year", "")
        G_kw.nodes[n]["venue"] = ""
    return G_kw


def compute_network_metrics(G):
    """Hitung metrik Slide 20: Degree, Weighted Degree, Betweenness, Modularity, Density + Klaster Louvain."""
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    if n_nodes == 0:
        return {"nodes": 0, "edges": 0, "density": 0.0, "modularity": 0.0, "n_clusters": 0}, pd.DataFrame(), {}

    density = float(nx.density(G))
    if n_edges > 0:
        comms = list(nx.community.louvain_communities(G, weight="weight", seed=42))
        comms.sort(key=len, reverse=True)
        modularity = float(nx.community.modularity(G, comms, weight="weight"))
    else:
        comms = [{n} for n in G.nodes()]
        modularity = 0.0

    cluster_of = {}
    for cid, cset in enumerate(comms, 1):
        for n in cset:
            cluster_of[n] = cid

    # Betweenness pada graf berbobot memakai jarak = 1 / weight (relasi kuat = jarak dekat)
    H = G.copy()
    for u, v, d in H.edges(data=True):
        w = max(float(d.get("weight", 1)), 1e-6)
        H[u][v]["dist"] = 1.0 / w
    betw = nx.betweenness_centrality(H, weight="dist", normalized=True) if n_edges > 0 else {n: 0.0 for n in G.nodes()}
    pr = pagerank_pure(G, weight="weight") if n_edges > 0 else {n: 1.0 / n_nodes for n in G.nodes()}

    rows = []
    for n in G.nodes():
        meta = G.nodes[n]
        rows.append({
            "node_id": n,
            "label": meta.get("label", n),
            "klaster": cluster_of[n],
            "degree": int(G.degree(n)),
            "weighted_degree": round(float(G.degree(n, weight="weight")), 2),
            "betweenness": round(float(betw.get(n, 0.0)), 4),
            "pagerank": round(float(pr.get(n, 0.0)), 5),
            "frekuensi": meta.get("freq", 0),
            "tahun": meta.get("tahun", ""),
        })
    df_m = pd.DataFrame(rows).sort_values(["weighted_degree", "betweenness"], ascending=False).reset_index(drop=True)
    summary = {
        "nodes": n_nodes,
        "edges": n_edges,
        "density": round(density, 4),
        "modularity": round(modularity, 4),
        "n_clusters": len(comms),
    }
    return summary, df_m, cluster_of


# -------------------------------------------- Unduh PDF (Lokal, OA, & Laporan) --
def build_pdf_zip(pdf_paths):
    """Gabungkan daftar file PDF lokal menjadi 1 arsip ZIP di memori."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in pdf_paths:
            path = Path(p)
            if path.exists() and path.is_file():
                zf.write(path, arcname=path.name)
    return buf.getvalue()


def find_open_access_pdf(doi):
    """Cari & coba unduh PDF legal Open Access lewat Unpaywall / OpenAlex berdasarkan DOI."""
    d = norm_doi(doi)
    if not d:
        return None, "", "", "Artikel tidak memiliki DOI."
    sess = requests.Session()
    sess.headers.update({"User-Agent": "SLRStudioBibliometrik/1.0 (mailto:research@example.org)"})

    candidates = []
    # 1. Unpaywall
    try:
        r = sess.get(f"https://api.unpaywall.org/v2/{d}", params={"email": "research@example.org"}, timeout=12)
        if r.status_code == 200:
            j = r.json()
            best = j.get("best_oa_location") or {}
            if best.get("url_for_pdf"):
                candidates.append(("Unpaywall", best["url_for_pdf"]))
            for loc in j.get("oa_locations") or []:
                if loc.get("url_for_pdf"):
                    candidates.append(("Unpaywall", loc["url_for_pdf"]))
    except requests.RequestException:
        pass

    # 2. OpenAlex
    try:
        r = sess.get(f"https://api.openalex.org/works/https://doi.org/{d}", timeout=12)
        if r.status_code == 200:
            w = r.json()
            oa = w.get("open_access") or {}
            if oa.get("oa_url"):
                candidates.append(("OpenAlex", oa["oa_url"]))
            best = w.get("best_oa_location") or {}
            if best.get("pdf_url"):
                candidates.append(("OpenAlex", best["pdf_url"]))
    except requests.RequestException:
        pass

    seen = set()
    uniq = []
    for src, url in candidates:
        if url and url not in seen:
            seen.add(url)
            uniq.append((src, url))

    if not uniq:
        return None, f"https://doi.org/{d}", "", "Tidak ditemukan tautan PDF Open Access (kemungkinan berbayar/paywall)."

    first_src, first_url = uniq[0]
    for src, url in uniq[:4]:
        try:
            resp = sess.get(url, timeout=18, allow_redirects=True)
            ctype = resp.headers.get("Content-Type", "").lower()
            if resp.status_code == 200 and (resp.content[:4] == b"%PDF" or "pdf" in ctype):
                return resp.content, url, src, ""
        except requests.RequestException:
            continue
    return None, first_url, first_src, "Tautan Open Access ditemukan, tetapi penerbit memblokir unduh otomatis — silakan buka tautan langsung di browser."


def generate_analysis_pdf_report(title_label, G_df, NODES, JR, summary_metrics=None, paragraf_metode=""):
    """Buat laporan ringkasan analisis bibliometrik (PDF 2 halaman) memakai matplotlib PdfPages."""
    buf = io.BytesIO()
    n_art = len(G_df)
    n_ref = int((~NODES["di_korpus"]).sum()) if len(NODES) and "di_korpus" in NODES.columns else 0
    n_jr = len(JR)
    yrs = pd.to_numeric(G_df["year"], errors="coerce").dropna().astype(int) if "year" in G_df.columns else pd.Series([], dtype=int)
    yr_span = f"{yrs.min()}–{yrs.max()}" if len(yrs) else "-"

    with PdfPages(buf) as pdf:
        # -------- Halaman 1: Ringkasan + Tren Tahun + Sumber Terbit Utama --------
        fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
        fig.patch.set_facecolor("#ffffff")

        fig.text(0.07, 0.94, "Laporan Analisis Bibliometrik Berbasis Graf (SLR Studio)",
                 fontsize=15, fontweight="bold", color="#111827")
        fig.text(0.07, 0.915, f"Dataset: {title_label}", fontsize=10, color="#4b5563")

        # Ringkasan angka
        kpi_lines = [
            f"Artikel Korpus: {n_art} ({yr_span})   |   Referensi Unik: {n_ref:,}   |   Jurnal Ko-sitasi: {n_jr:,}",
        ]
        if summary_metrics and summary_metrics.get("nodes"):
            kpi_lines.append(
                f"Metrik Terakhir — Node: {summary_metrics['nodes']} | Edge: {summary_metrics['edges']} | "
                f"Density: {summary_metrics['density']:.4f} | Klaster Louvain: {summary_metrics['n_clusters']} | "
                f"Modularity: {summary_metrics['modularity']:.3f}"
            )
        fig.text(0.07, 0.875, "\n".join(kpi_lines), fontsize=9.5, color="#1f2937",
                 bbox=dict(boxstyle="round,pad=0.6", facecolor="#f3f4f6", edgecolor="#d1d5db"))

        # Plot 1: Tren publikasi per tahun
        ax1 = fig.add_axes([0.10, 0.54, 0.82, 0.27])
        if len(yrs):
            yc = yrs.value_counts().sort_index()
            ax1.bar(yc.index.astype(str), yc.values, color="#6d28d9")
            for idx_b, val in enumerate(yc.values):
                ax1.text(idx_b, val + 0.15, str(val), ha="center", va="bottom", fontsize=8)
            ax1.set_title("Tren Publikasi Korpus per Tahun", fontsize=11, fontweight="bold")
            ax1.set_ylabel("Jumlah Artikel", fontsize=9)
            ax1.grid(axis="y", alpha=0.25)
        else:
            ax1.text(0.5, 0.5, "Data tahun tidak tersedia", ha="center", va="center")
            ax1.axis("off")

        # Plot 2: Top 8 sumber terbit utama
        ax2 = fig.add_axes([0.38, 0.11, 0.54, 0.34])
        if "journal" in G_df.columns:
            js = G_df["journal"].fillna("").astype(str).str.strip()
            js = js[js != ""].value_counts().head(8)
            if len(js):
                labels = [s if len(s) <= 38 else s[:37] + "…" for s in js.index[::-1]]
                ax2.barh(labels, js.values[::-1], color="#0891b2")
                ax2.set_title("Top 8 Sumber Terbit Utama (Korpus)", fontsize=11, fontweight="bold")
                ax2.set_xlabel("Jumlah Artikel", fontsize=9)
                ax2.tick_params(axis="y", labelsize=8)
                ax2.grid(axis="x", alpha=0.25)
            else:
                ax2.axis("off")
        else:
            ax2.axis("off")

        pdf.savefig(fig)
        plt.close(fig)

        # -------- Halaman 2: Top Referensi + Top Jurnal Ko-sitasi + Metode --------
        fig2 = plt.figure(figsize=(8.27, 11.69))
        fig2.patch.set_facecolor("#ffffff")
        fig2.text(0.07, 0.94, "Temuan Referensi, Ko-sitasi Jurnal & Ringkasan Metode",
                  fontsize=14, fontweight="bold", color="#111827")

        ax3 = fig2.add_axes([0.42, 0.59, 0.50, 0.30])
        refs = NODES[~NODES["di_korpus"]].sort_values("dikutip_oleh_korpus", ascending=False).head(8) if len(NODES) and "di_korpus" in NODES.columns else pd.DataFrame()
        if len(refs):
            rlab = [(str(t)[:40] + "…" if len(str(t)) > 40 else str(t)) for t in refs["judul"].tolist()[::-1]]
            rval = refs["dikutip_oleh_korpus"].tolist()[::-1]
            ax3.barh(rlab, rval, color="#db2777")
            ax3.set_title("Top 8 Referensi Paling Sering Dikutip", fontsize=11, fontweight="bold")
            ax3.set_xlabel("Dikutip oleh N Artikel Korpus", fontsize=9)
            ax3.tick_params(axis="y", labelsize=8)
            ax3.grid(axis="x", alpha=0.25)
        else:
            ax3.text(0.5, 0.5, "Data referensi belum tersedia", ha="center", va="center")
            ax3.axis("off")

        ax4 = fig2.add_axes([0.42, 0.25, 0.50, 0.27])
        if len(JR) and "total_kekuatan_kosita" in JR.columns:
            top_jr = JR.head(8)
            jlab = [(str(t)[:40] + "…" if len(str(t)) > 40 else str(t)) for t in top_jr["jurnal"].tolist()[::-1]]
            jval = top_jr["total_kekuatan_kosita"].tolist()[::-1]
            ax4.barh(jlab, jval, color="#4f46e5")
            ax4.set_title("Top 8 Jurnal dengan Kekuatan Ko-sitasi Tertinggi", fontsize=11, fontweight="bold")
            ax4.set_xlabel("Total Kekuatan Ko-sitasi", fontsize=9)
            ax4.tick_params(axis="y", labelsize=8)
            ax4.grid(axis="x", alpha=0.25)
        else:
            ax4.text(0.5, 0.5, "Data ko-sitasi jurnal belum tersedia", ha="center", va="center")
            ax4.axis("off")

        wrapped = textwrap.fill(paragraf_metode or "Laporan dihasilkan secara otomatis oleh SLR Studio.", width=95)
        fig2.text(0.07, 0.19, "Ringkasan Metode:", fontsize=10, fontweight="bold", color="#111827")
        fig2.text(0.07, 0.05, wrapped, fontsize=8.5, color="#374151", va="bottom",
                  bbox=dict(boxstyle="round,pad=0.5", facecolor="#f9fafb", edgecolor="#d1d5db"))

        pdf.savefig(fig2)
        plt.close(fig2)

    return buf.getvalue()


# -------------------------------------- Graf Interaktif vis-network & Ekspor --
def build_vis_network_html(G, cluster_map=None, title="Graf Interaktif", color_mode="cluster", height=620):
    """Render graf NetworkX menjadi HTML vis-network interaktif (seret, zoom, cari, klik simpul)."""
    import html as _html

    if G.number_of_nodes() == 0:
        return ""

    palette = [
        "#8b5cf6", "#22d3ee", "#f472b6", "#34d399", "#fbbf24",
        "#60a5fa", "#fb7185", "#a78bfa", "#38bdf8", "#f97316",
    ]
    wdeg = {n: float(G.degree(n, weight="weight")) for n in G.nodes()}
    top_lbl = {n for n, _ in sorted(wdeg.items(), key=lambda x: -x[1])[:24]}
    vals_y = []
    if color_mode == "year":
        for n in G.nodes():
            yv = G.nodes[n].get("avg_year") or G.nodes[n].get("tahun")
            try:
                if yv is not None and str(yv).strip() != "":
                    vals_y.append(float(yv))
            except (TypeError, ValueError):
                pass
    ymin, ymax = (min(vals_y), max(vals_y)) if vals_y else (2020.0, 2026.0)
    yspan = (ymax - ymin) or 1.0

    def _year_color(yv):
        try:
            t = max(0.0, min(1.0, (float(yv) - ymin) / yspan))
        except (TypeError, ValueError):
            t = 0.5
        r = int(49 + t * (244 - 49))
        g = int(46 + t * (114 - 46))
        b = int(129 + t * (182 - 129))
        return f"rgb({r},{g},{b})"

    nodes_js = []
    for n in G.nodes():
        meta = G.nodes[n]
        lbl_full = str(meta.get("label", n))
        short_lbl = lbl_full if len(lbl_full) <= 24 else lbl_full[:23] + "…"
        cid = int((cluster_map or {}).get(n, 1))
        yr_v = meta.get("avg_year") or meta.get("tahun") or ""
        col = _year_color(yr_v) if color_mode == "year" else palette[(cid - 1) % len(palette)]
        deg_i = int(G.degree(n))
        wd_i = round(wdeg[n], 2)
        nodes_js.append({
            "id": str(n),
            "label": short_lbl if n in top_lbl else "",
            "value": max(1.0, wd_i),
            "color": {"background": col, "border": "#f8fafc", "highlight": {"background": "#fbbf24", "border": "#ffffff"}},
            "title": f"{lbl_full}\nKlaster #{cid} | Tahun: {yr_v or '-'} | Degree: {deg_i} | Weighted Degree: {wd_i}",
            "meta": {
                "title": lbl_full,
                "detail": f"Klaster #{cid} | Tahun/Rata: {yr_v or '-'} | Degree: {deg_i} | Weighted Degree: {wd_i}",
            },
        })

    edges_js = []
    for u, v, d in G.edges(data=True):
        w = float(d.get("weight", 1))
        lu = str(G.nodes[u].get("label", u))
        lv = str(G.nodes[v].get("label", v))
        edges_js.append({
            "from": str(u),
            "to": str(v),
            "value": w,
            "width": 0.8 + min(w, 10) * 0.6,
            "title": f"{lu[:55]} <-> {lv[:55]}\nBobot: {w:g}",
        })

    payload = json.dumps({"nodes": nodes_js, "edges": edges_js}, ensure_ascii=False)
    safe_title = _html.escape(title)
    if color_mode == "year":
        legend_html = f'<span>Warna = Rata-rata Tahun ({int(ymin)} &rarr; {int(ymax)})</span>'
    else:
        counts = Counter((cluster_map or {}).get(n, 1) for n in G.nodes())
        legend_html = "".join(
            f'<span><i class="dot" style="background:{palette[(cid - 1) % len(palette)]};"></i>Klaster #{cid} ({cnt})</span>'
            for cid, cnt in sorted(counts.items())[:10]
        )

    return f"""<!DOCTYPE html><html lang="id"><head><meta charset="utf-8"><style>
*{{box-sizing:border-box;margin:0;padding:0}}body{{background:#0a0e1a;color:#e6e9f2;font-family:Inter,'Segoe UI',sans-serif;overflow:hidden}}
.topbar{{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:9px 14px;background:#121a2e;border-bottom:1px solid #243051;font-size:13px}}
.title{{font-weight:600;color:#f8fafc;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
.controls{{display:flex;align-items:center;gap:6px;flex-shrink:0}}
.search{{background:#0a0e1a;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:4px 8px;font-size:11.5px;width:160px}}
button{{background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:6px;padding:4px 9px;font-size:11.5px;cursor:pointer}}
.legendbar{{display:flex;flex-wrap:wrap;gap:10px;padding:6px 14px;background:#0f172a;border-bottom:1px solid #1e293b;font-size:11.5px;color:#cbd5e1}}
.dot{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px;vertical-align:middle}}
#net{{width:100%;height:{height - 134}px;background:radial-gradient(circle at 50% 45%,#151e38 0%,#0a0e1a 100%)}}
.info{{height:62px;padding:8px 14px;background:#121a2e;border-top:1px solid #243051;font-size:12px;line-height:1.4;overflow-y:auto;color:#cbd5e1}}
.info strong{{color:#67e8f9}}
</style><script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script></head><body>
<div class="topbar"><div class="title">{safe_title}</div><div class="controls">
<input class="search" type="text" placeholder="Cari simpul..." oninput="cariNode(this.value)">
<button onclick="net.fit({{animation:true}})">Reset View</button><button id="btnPhys" onclick="togglePhys()">Pause Physics</button>
</div></div><div class="legendbar">{legend_html}</div><div id="net"></div>
<div class="info" id="info"><strong>Graf Interaktif:</strong> Seret simpul, scroll untuk zoom, ketik di kotak pencarian, atau <b>klik/hover simpul</b> untuk detail metrik.</div>
<script>
const DATA={payload};const nodesDS=new vis.DataSet(DATA.nodes),edgesDS=new vis.DataSet(DATA.edges);let physOn=true;
const net=new vis.Network(document.getElementById('net'),{{nodes:nodesDS,edges:edgesDS}},{{
  nodes:{{shape:'dot',scaling:{{min:10,max:36,label:{{enabled:true,min:10,max:15,drawThreshold:5}}}},font:{{color:'#e6e9f2',strokeWidth:3,strokeColor:'#0a0e1a'}}}},
  edges:{{smooth:{{type:'continuous'}},color:{{color:'rgba(139,150,190,0.38)',highlight:'#22d3ee',hover:'#fbbf24'}}}},
  interaction:{{hover:true,navigationButtons:true,tooltipDelay:120,hideEdgesOnDrag:true}},
  physics:{{enabled:true,solver:'forceAtlas2Based',forceAtlas2Based:{{gravitationalConstant:-50,centralGravity:0.012,springLength:115,springConstant:0.06,avoidOverlap:0.55}},stabilization:{{iterations:200,fit:true}}}}
}});
net.once('stabilizationIterationsDone',()=>{{physOn=false;net.setOptions({{physics:{{enabled:false}}}});document.getElementById('btnPhys').textContent='Resume Physics';}});
function togglePhys(){{physOn=!physOn;net.setOptions({{physics:{{enabled:physOn}}}});document.getElementById('btnPhys').textContent=physOn?'Pause Physics':'Resume Physics';}}
function esc(s){{return String(s||'').replace(/</g,'&lt;').replace(/>/g,'&gt;');}}
function showMeta(id){{const n=nodesDS.get(id);if(!n||!n.meta)return;document.getElementById('info').innerHTML='<strong>'+esc(n.meta.title)+'</strong><br>'+esc(n.meta.detail);}}
function cariNode(q){{q=(q||'').trim().toLowerCase();if(!q){{net.unselectAll();return;}}const hit=DATA.nodes.find(n=>n.meta&&(n.meta.title+' '+n.meta.detail).toLowerCase().includes(q));if(hit){{net.selectNodes([hit.id]);net.focus(hit.id,{{scale:1.35,animation:{{duration:350}}}});showMeta(hit.id);}}}}
net.on('click',p=>{{if(p.nodes.length)showMeta(p.nodes[0]);}});net.on('hoverNode',p=>showMeta(p.node));
</script></body></html>"""


def _fast_cluster_summary(Gm):
    n_nodes = Gm.number_of_nodes()
    n_edges = Gm.number_of_edges()
    if n_nodes == 0:
        return {"nodes": 0, "edges": 0, "density": 0.0, "modularity": 0.0, "n_clusters": 0}
    dens = float(nx.density(Gm))
    if n_edges > 0:
        comms = list(nx.community.louvain_communities(Gm, weight="weight", seed=42))
        mod = float(nx.community.modularity(Gm, comms, weight="weight"))
        n_cl = len(comms)
    else:
        mod, n_cl = 0.0, n_nodes
    return {"nodes": n_nodes, "edges": n_edges, "density": round(dens, 4), "modularity": round(mod, 4), "n_clusters": n_cl}


def sensitivity_table(graph_type, mentah_data, df, k_min=2, w_min=2, s_min=2, kw_min=3, exclude_venues=(), synonym_text=DEFAULT_SYNONYMS):
    """Uji sensitivitas ambang batas cepat untuk menilai kestabilan klaster (PPT Slide 22)."""
    rows = []
    if graph_type == "Ko-sitasi Referensi":
        param_name = "k (min kutipan) & w (min ko-sitasi)"
        tests = [(2, 1), (2, 2), (2, 3), (3, 2), (3, 3), (4, 2)]
        for kv, wv in tests:
            Gm = build_graph_for_metrics(graph_type, mentah_data, df, k_min=kv, w_min=wv, exclude_venues=exclude_venues, synonym_text=synonym_text)
            sm = _fast_cluster_summary(Gm)
            rows.append({
                "Ambang": f"k>={kv}, w>={wv}", "Node": sm["nodes"], "Edge": sm["edges"],
                "Density": sm["density"], "Klaster": sm["n_clusters"], "Modularity": sm["modularity"],
                "Status (>0,30)": "Jelas" if sm["modularity"] > 0.30 else "Lemah",
            })
    elif graph_type == "Kopling Bibliografis (Paper–Paper)":
        param_name = "s (min referensi bersama)"
        for sv in range(1, 6):
            Gm = build_graph_for_metrics(graph_type, mentah_data, df, s_min=sv)
            sm = _fast_cluster_summary(Gm)
            rows.append({
                "Ambang": f"s>={sv}", "Node": sm["nodes"], "Edge": sm["edges"],
                "Density": sm["density"], "Klaster": sm["n_clusters"], "Modularity": sm["modularity"],
                "Status (>0,30)": "Jelas" if sm["modularity"] > 0.30 else "Lemah",
            })
    elif graph_type == "Ko-sitasi Jurnal":
        param_name = "w (min ko-sitasi jurnal)"
        for wv in range(1, 6):
            Gm = build_graph_for_metrics(graph_type, mentah_data, df, w_min=wv, exclude_venues=exclude_venues)
            sm = _fast_cluster_summary(Gm)
            rows.append({
                "Ambang": f"w>={wv}", "Node": sm["nodes"], "Edge": sm["edges"],
                "Density": sm["density"], "Klaster": sm["n_clusters"], "Modularity": sm["modularity"],
                "Status (>0,30)": "Jelas" if sm["modularity"] > 0.30 else "Lemah",
            })
    else:
        param_name = "min kemunculan & ko-kemunculan kata kunci"
        for kv, wv in [(2, 1), (2, 2), (3, 2), (3, 3), (4, 2), (5, 2)]:
            Gm = build_graph_for_metrics(graph_type, mentah_data, df, kw_min=kv, w_min=wv, synonym_text=synonym_text)
            sm = _fast_cluster_summary(Gm)
            rows.append({
                "Ambang": f"occ>={kv}, co>={wv}", "Node": sm["nodes"], "Edge": sm["edges"],
                "Density": sm["density"], "Klaster": sm["n_clusters"], "Modularity": sm["modularity"],
                "Status (>0,30)": "Jelas" if sm["modularity"] > 0.30 else "Lemah",
            })
    return param_name, pd.DataFrame(rows)


def export_graph_bytes(G, fmt="gexf"):
    """Ekspor graf NetworkX ke format GEXF atau GraphML untuk Gephi / VOSviewer (Slide 23)."""
    H = nx.Graph()
    for n, attrs in G.nodes(data=True):
        safe_attrs = {}
        for k, v in attrs.items():
            if v is not None:
                safe_attrs[str(k)] = v if isinstance(v, (int, float, bool)) else str(v)
        H.add_node(str(n), **safe_attrs)
    for u, v, attrs in G.edges(data=True):
        H.add_edge(str(u), str(v), weight=float(attrs.get("weight", 1)))
    buf = io.BytesIO()
    if fmt == "graphml":
        nx.write_graphml(H, buf)
    else:
        nx.write_gexf(H, buf)
    return buf.getvalue()
