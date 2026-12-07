# =============================================================================
# jalankan.py — Menjalankan: 1) cari artikel, 2) unduh PDF, 3) ekstrak referensi + graf ko-sitasi
# Simpan di folder yang sama dengan slr_fetch.py, kueri.py, unduh_pdf.py, referensi_graf.py.
# Pasang modul sekali: py -m pip install requests networkx matplotlib
#
# KEAMANAN: JANGAN tulis API key di file ini. Set di PowerShell sebelum menjalankan:
#   $env:SCOPUS_API_KEY="key_elsevier"
# =============================================================================
import os
import subprocess
import sys
from pathlib import Path

# ----------------------------- PENGATURAN ------------------------------------
EMAIL = "sujatmikosuud@gmail.com"      # untuk OpenAlex, Unpaywall, Crossref
DATABASE = ["scopus", "sciencedirect"]     # WoS dilewati (akses ditolak Clarivate)
FILE_KUERI = "kueri.py"
FOLDER_HASIL = "hasil_slr"
FOLDER_PDF = "pdf_slr"
FOLDER_GRAF = "hasil_graf"
TARGET = ""            # opsional: DOI, judul, atau nama jurnal yang ingin dianalisis ko-sitasinya
MITRA = 2              # jumlah mitra ko-sitasi per target
TAHAP = ["cari", "unduh", "graf"]          # pilih sebagian saja bila perlu
# -----------------------------------------------------------------------------

os.chdir(Path(__file__).resolve().parent)
if not os.environ.get("SCOPUS_API_KEY"):
    sys.exit("SCOPUS_API_KEY belum diset. PowerShell:  $env:SCOPUS_API_KEY=\"key_anda\"")

if "cari" in TAHAP:
    subprocess.run([sys.executable, "slr_fetch.py", "--sources", *DATABASE,
                    "--config", FILE_KUERI, "--out", FOLDER_HASIL, "--email", EMAIL])
if "unduh" in TAHAP:
    subprocess.run([sys.executable, "unduh_pdf.py", "--email", EMAIL,
                    "--csv", f"{FOLDER_HASIL}/hasil_gabungan.csv", "--out", FOLDER_PDF])
if "graf" in TAHAP:
    cmd = [sys.executable, "referensi_graf.py", "--email", EMAIL,
           "--csv", f"{FOLDER_HASIL}/hasil_gabungan.csv", "--out", FOLDER_GRAF, "--mitra", str(MITRA)]
    if TARGET:
        cmd += ["--target", TARGET]
    subprocess.run(cmd)
