# =============================================================================
# kueri.py — Kueri pencarian (dibaca otomatis oleh slr_fetch.py)
# TOPIK: Klasifikasi multi-label untuk mendeteksi cyberbullying, ujaran kebencian (hate speech),
#        atau sarkasme pada komentar TikTok/X (Twitter) dengan metode hybrid
#        (mis. IndoBERT + BiLSTM atau fitur leksikal).
#
# 4 kelompok kata kunci (digabung AND; di dalam kelompok cukup salah satu = OR):
#   K1 tugas     : multi-label
#   K2 fenomena  : cyberbullying / hate speech / sarcasm / offensive / abusive / toxic
#   K3 platform  : TikTok / Twitter(X) / tweets / social media comments
#   K4 metode    : IndoBERT / BERT / BiLSTM / hybrid / leksikal
# =============================================================================

TAHUN_MULAI = 2016
TAHUN_AKHIR = 2026

# --- Scopus (LIMIT-TO tidak berlaku di API; pakai DOCTYPE() dan LANGUAGE()) ---
SCOPUS = (
    'TITLE-ABS-KEY(("multi-label" OR "multilabel" OR "multi-label classification" '
    'OR "multilabel classification") '
    'AND ("cyberbullying" OR "hate speech" OR "sarcasm" OR "offensive language" '
    'OR "abusive language" OR "toxic comment*") '
    'AND ("TikTok" OR "Twitter" OR "tweets" OR "social media" OR "user comments") '
    'AND ("IndoBERT" OR "BERT" OR "BiLSTM" OR "hybrid model" OR "hybrid approach" '
    'OR "lexical features" OR "lexicon-based")) '
    'AND (DOCTYPE(ar) OR DOCTYPE(cp)) AND LANGUAGE(english)'
)

# --- Web of Science (TS = Topic) ---
WOS = (
    'TS=("multi-label" OR "multilabel" OR "multi-label classification" '
    'OR "multilabel classification") '
    'AND TS=("cyberbullying" OR "hate speech" OR "sarcasm" OR "offensive language" '
    'OR "abusive language" OR "toxic comment*") '
    'AND TS=("TikTok" OR "Twitter" OR "tweets" OR "social media" OR "user comments") '
    'AND TS=("IndoBERT" OR "BERT" OR "BiLSTM" OR "hybrid model" OR "hybrid approach" '
    'OR "lexical features" OR "lexicon-based")'
)

# --- ScienceDirect: "title" AND "qs" (isi lengkap), masing-masing maks 250 karakter.
#     Dibagi 2 kueri yang saling melengkapi (hasil digabung, duplikat dibuang).
SCIENCEDIRECT = [
    {   # Kueri 1: judul memuat fenomena; isi memuat multi-label + metode + platform
        "title": (
            '"cyberbullying" OR "hate speech" OR "sarcasm" OR "offensive language" '
            'OR "toxic comment"'
        ),
        "qs": (
            '("multi-label" OR multilabel) AND ("IndoBERT" OR BERT OR BiLSTM '
            'OR "hybrid model") AND (TikTok OR Twitter OR "social media")'
        ),
    },
    {   # Kueri 2: judul memuat multi-label/metode; isi memuat fenomena + platform
        "title": (
            '"multi-label" OR multilabel OR IndoBERT OR BiLSTM'
        ),
        "qs": (
            '("cyberbullying" OR "hate speech" OR sarcasm) AND '
            '(TikTok OR Twitter OR tweets OR "social media comments")'
        ),
    },
]
