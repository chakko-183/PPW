#!/usr/bin/env python3
"""
unduh_pdf.py — Unduh PDF artikel dari hasil_gabungan.csv (keluaran slr_fetch.py)
dan buat DAFTAR REFERENSI yang PDF-nya tidak dapat diunduh.

Hanya memakai jalur LEGAL:
  1. Elsevier Article Retrieval API (DOI 10.1016/...; butuh akses institusi: jalankan dari
     jaringan/VPN kampus, atau isi SCOPUS_INSTTOKEN jika pustakawan memberikan)
  2. Unpaywall  (versi open access resmi)           -> wajib isi email
  3. OpenAlex   (lokasi open access)
  4. Semantic Scholar (openAccessPdf)
Tidak memakai Sci-Hub atau sumber ilegal lain.

Pemakaian:
  python unduh_pdf.py --email anda@kampus.ac.id
  python unduh_pdf.py --email anda@kampus.ac.id --csv hasil_slr/hasil_gabungan.csv --out pdf_slr
  python unduh_pdf.py --email anda@kampus.ac.id --limit 20     # uji coba 20 artikel pertama
  python unduh_pdf.py --email anda@kampus.ac.id --ulang-gagal  # coba lagi yang sebelumnya gagal

Skrip bisa dihentikan dan dijalankan ulang: PDF yang sudah ada dilewati.

Keluaran (folder --out, bawaan: pdf_slr):
  *.pdf                           PDF yang berhasil
  log_unduh.csv                   status tiap artikel (berhasil/gagal, jalur, alasan)
  daftar_referensi_gagal.csv      referensi yang PDF-nya tidak terunduh (+ link DOI, alasan)
  daftar_referensi_gagal.txt      versi teks siap tempel (gaya APA sederhana)
  ringkasan_unduh.txt             angka untuk PRISMA: "reports sought" & "reports not retrieved"
"""
import argparse
import csv
import datetime as dt
import os
import re
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:
    sys.exit("Modul 'requests' belum terpasang. Jalankan: pip install requests")

ELSEVIER_KEY = os.environ.get("SCOPUS_API_KEY", "")
ELSEVIER_INSTTOKEN = os.environ.get("SCOPUS_INSTTOKEN", "")
S2_KEY = os.environ.get("S2_API_KEY", "")

UA = "Mozilla/5.0 (compatible; slr-pdf/1.0)"
LOG_FIELDS = ["no", "doi", "year", "title", "status", "jalur", "file", "alasan"]


def log(msg):
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def safe_name(rec, no):
    first = (rec.get("authors", "").split(";")[0].split(",")[0].strip() or "anon")
    first = re.sub(r"[^A-Za-z0-9]", "", first)[:20] or "anon"
    doi = re.sub(r"[^A-Za-z0-9]+", "_", rec.get("doi", "") or f"nodoi{no}")[:60]
    return f"{rec.get('year', '') or 'nd'}_{first}_{doi}.pdf"


def get_pdf(session, url, headers=None, label=""):
    """Unduh url; sukses hanya jika isinya benar-benar PDF. Kembalikan (bytes|None, alasan)."""
    try:
        r = session.get(url, headers=headers, timeout=60, allow_redirects=True, stream=False)
    except requests.RequestException as e:
        return None, f"{label}: galat jaringan ({type(e).__name__})"
    if r.status_code == 200:
        if r.content[:5] == b"%PDF-":
            return r.content, ""
        return None, f"{label}: bukan PDF (halaman web/paywall)"
    if r.status_code in (401, 403):
        return None, f"{label}: akses ditolak HTTP {r.status_code} (tidak ada hak akses/paywall)"
    if r.status_code == 404:
        return None, f"{label}: tidak ditemukan (404)"
    if r.status_code == 429:
        time.sleep(5)
        return None, f"{label}: dibatasi (429)"
    return None, f"{label}: HTTP {r.status_code}"


def via_elsevier(session, doi):
    if not ELSEVIER_KEY:
        return None, "Elsevier: SCOPUS_API_KEY kosong"
    if not doi.startswith("10.1016/"):
        return None, ""          # bukan DOI Elsevier, lewati tanpa mencatat alasan
    h = {"X-ELS-APIKey": ELSEVIER_KEY, "Accept": "application/pdf", "User-Agent": UA}
    if ELSEVIER_INSTTOKEN:
        h["X-ELS-Insttoken"] = ELSEVIER_INSTTOKEN
    return get_pdf(session, f"https://api.elsevier.com/content/article/doi/{doi}", h, "Elsevier")


def via_unpaywall(session, doi, email):
    try:
        r = session.get(f"https://api.unpaywall.org/v2/{doi}", params={"email": email}, timeout=30)
    except requests.RequestException as e:
        return None, f"Unpaywall: galat jaringan ({type(e).__name__})"
    if r.status_code == 404:
        return None, "Unpaywall: DOI tidak ada di basis data"
    if r.status_code != 200:
        return None, f"Unpaywall: HTTP {r.status_code}"
    d = r.json()
    if not d.get("is_oa"):
        return None, "Unpaywall: tidak open access (berlangganan)"
    urls = []
    for loc in [d.get("best_oa_location")] + (d.get("oa_locations") or []):
        if loc and loc.get("url_for_pdf") and loc["url_for_pdf"] not in urls:
            urls.append(loc["url_for_pdf"])
    why = "Unpaywall: OA tetapi tautan PDF tidak bisa diunduh langsung"
    for u in urls:
        data, why2 = get_pdf(session, u, {"User-Agent": UA}, "Unpaywall")
        if data:
            return data, ""
        why = why2
    return None, why


def via_openalex(session, doi, email):
    try:
        r = session.get(f"https://api.openalex.org/works/doi:{doi}",
                        params={"mailto": email, "select": "best_oa_location,locations,open_access"},
                        timeout=30)
    except requests.RequestException as e:
        return None, f"OpenAlex: galat jaringan ({type(e).__name__})"
    if r.status_code != 200:
        return None, f"OpenAlex: HTTP {r.status_code}"
    d = r.json()
    urls = []
    for loc in [d.get("best_oa_location")] + (d.get("locations") or []):
        if loc and loc.get("pdf_url") and loc["pdf_url"] not in urls:
            urls.append(loc["pdf_url"])
    if not urls:
        return None, "OpenAlex: tidak ada PDF open access"
    why = ""
    for u in urls:
        data, why = get_pdf(session, u, {"User-Agent": UA}, "OpenAlex")
        if data:
            return data, ""
    return None, why


def via_s2(session, doi):
    h = {"x-api-key": S2_KEY} if S2_KEY else {}
    try:
        r = session.get(f"https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}",
                        params={"fields": "openAccessPdf"}, headers=h, timeout=30)
    except requests.RequestException as e:
        return None, f"SemanticScholar: galat jaringan ({type(e).__name__})"
    if r.status_code != 200:
        return None, f"SemanticScholar: HTTP {r.status_code}"
    oa = (r.json() or {}).get("openAccessPdf") or {}
    if not oa.get("url"):
        return None, "SemanticScholar: tidak ada PDF open access"
    return get_pdf(session, oa["url"], {"User-Agent": UA}, "SemanticScholar")


def apa_ref(r):
    au = [a.strip() for a in r.get("authors", "").split(";") if a.strip()]
    if not au:
        au_s = "[Penulis tidak tercatat]"
    elif len(au) == 1:
        au_s = au[0]
    elif len(au) <= 6:
        au_s = ", ".join(au[:-1]) + ", & " + au[-1]
    else:
        au_s = ", ".join(au[:6]) + ", et al."
    doi = r.get("doi", "")
    tail = f" https://doi.org/{doi}" if doi else ""
    return f"{au_s} ({r.get('year') or 'n.d.'}). {r.get('title', '').rstrip('.')}. {r.get('journal', '')}.{tail}"


def main():
    ap = argparse.ArgumentParser(description="Unduh PDF artikel SLR + daftar yang gagal.")
    ap.add_argument("--csv", default="hasil_slr/hasil_gabungan.csv")
    ap.add_argument("--out", default="pdf_slr")
    ap.add_argument("--email", required=True, help="email Anda (wajib untuk Unpaywall/OpenAlex)")
    ap.add_argument("--limit", type=int, default=0, help="batasi jumlah artikel (uji coba)")
    ap.add_argument("--ulang-gagal", action="store_true", help="coba lagi artikel yang gagal")
    ap.add_argument("--jeda", type=float, default=1.0, help="jeda antar-artikel (detik)")
    args = ap.parse_args()

    src = Path(args.csv)
    if not src.exists():
        sys.exit(f"{src} tidak ditemukan. Jalankan slr_fetch.py dulu.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(src, encoding="utf-8-sig", newline="") as f:
        recs = list(csv.DictReader(f))
    if args.limit:
        recs = recs[:args.limit]
    log(f"{len(recs)} artikel akan diproses -> {out}/")

    # muat log sebelumnya (agar bisa dilanjutkan)
    log_path = out / "log_unduh.csv"
    prev = {}
    if log_path.exists():
        with open(log_path, encoding="utf-8-sig", newline="") as f:
            prev = {row["doi"] or row["title"]: row for row in csv.DictReader(f)}

    session = requests.Session()
    session.headers["User-Agent"] = UA
    rows = []
    for no, r in enumerate(recs, 1):
        key = r.get("doi") or r.get("title", "")
        old = prev.get(key)
        fname = safe_name(r, no)
        base = {"no": no, "doi": r.get("doi", ""), "year": r.get("year", ""),
                "title": r.get("title", "")}
        if (out / fname).exists():
            rows.append({**base, "status": "berhasil", "jalur": (old or {}).get("jalur", "sudah ada"),
                         "file": fname, "alasan": ""})
            continue
        if old and old["status"] == "gagal" and not args.ulang_gagal:
            rows.append(old)
            continue
        if not r.get("doi"):
            rows.append({**base, "status": "gagal", "jalur": "", "file": "",
                         "alasan": "Tidak ada DOI di rekaman"})
            continue

        reasons, data, jalur = [], None, ""
        for nama, fn in (("Elsevier", lambda: via_elsevier(session, r["doi"])),
                         ("Unpaywall", lambda: via_unpaywall(session, r["doi"], args.email)),
                         ("OpenAlex", lambda: via_openalex(session, r["doi"], args.email)),
                         ("SemanticScholar", lambda: via_s2(session, r["doi"]))):
            data, why = fn()
            if data:
                jalur = nama
                break
            if why:
                reasons.append(why)
        if data:
            (out / fname).write_bytes(data)
            rows.append({**base, "status": "berhasil", "jalur": jalur, "file": fname, "alasan": ""})
            log(f"[{no}/{len(recs)}] OK  ({jalur}) {fname}")
        else:
            rows.append({**base, "status": "gagal", "jalur": "", "file": "",
                         "alasan": " | ".join(reasons)})
            log(f"[{no}/{len(recs)}] GAGAL {r['doi']}")
        # simpan log berkala agar aman bila dihentikan
        if no % 10 == 0:
            _write(log_path, rows, LOG_FIELDS)
        time.sleep(args.jeda)

    _write(log_path, rows, LOG_FIELDS)

    # ---- daftar referensi gagal ----
    by_key = {(x.get("doi") or x.get("title", "")): x for x in recs}
    gagal = [row for row in rows if row["status"] == "gagal"]
    fail_rows, lines = [], []
    for n, row in enumerate(gagal, 1):
        r = by_key.get(row["doi"] or row["title"], {})
        fail_rows.append({"no": n, "referensi": apa_ref(r) if r else row["title"],
                          "doi": row["doi"], "link": f"https://doi.org/{row['doi']}" if row["doi"] else "",
                          "database": r.get("source", ""), "tahun": row["year"],
                          "alasan_gagal": row["alasan"]})
        lines.append(f"{n}. {apa_ref(r) if r else row['title']}")
    _write(out / "daftar_referensi_gagal.csv", fail_rows,
           ["no", "referensi", "doi", "link", "database", "tahun", "alasan_gagal"])
    (out / "daftar_referensi_gagal.txt").write_text(
        "DAFTAR REFERENSI DENGAN PDF YANG TIDAK DAPAT DIUNDUH\n"
        f"Dibuat: {dt.date.today()}  |  Jumlah: {len(gagal)}\n\n" + "\n".join(lines) + "\n",
        encoding="utf-8")

    ok = len(rows) - len(gagal)
    ringkas = (f"Tanggal                         : {dt.date.today()}\n"
               f"Laporan dicari untuk diunduh    : {len(rows)}   (PRISMA: reports sought for retrieval)\n"
               f"PDF berhasil diunduh            : {ok}\n"
               f"Laporan tidak diperoleh         : {len(gagal)}   (PRISMA: reports not retrieved)\n")
    (out / "ringkasan_unduh.txt").write_text(ringkas, encoding="utf-8")
    log("SELESAI\n" + ringkas)
    log(f"Daftar gagal: {out / 'daftar_referensi_gagal.csv'}")


def _write(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()