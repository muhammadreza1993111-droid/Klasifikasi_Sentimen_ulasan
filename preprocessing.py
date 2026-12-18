"""Preprocessing dataset ulasan e-commerce berbahasa Indonesia (Tugas 2).

Sumber data mentah : labeledReview.datasetFix.json (11.606 ulasan, label 1=positif, 0=negatif)
Hasil              : hasil_preprocessing.csv (kolom: teks_bersih, sentimen)

Tahapan preprocessing:
1. Case folding (huruf kecil)
2. Menghapus URL, mention/hashtag, angka, tanda baca, dan karakter non-huruf
3. Normalisasi kata tidak baku (slang) dan pengulangan huruf berlebihan
4. Tokenisasi
5. Stopword removal (Sastrawi, kata negasi dipertahankan)
6. Stemming (Sastrawi)
"""
import json
import os
import re
from functools import lru_cache

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_FILE = os.path.join(BASE_DIR, "labeledReview.datasetFix.json")
OUT_FILE = os.path.join(BASE_DIR, "hasil_preprocessing.csv")
STEM_CACHE_FILE = os.path.join(BASE_DIR, "stem_map.json")

SLANG = {
    "yg": "yang", "sy": "saya", "sya": "saya", "lg": "lagi", "tp": "tapi",
    "tpi": "tapi", "ga": "tidak", "gak": "tidak", "ngga": "tidak", "nggak": "tidak",
    "gk": "tidak", "tdk": "tidak", "dgn": "dengan", "utk": "untuk", "krn": "karena",
    "karna": "karena", "sm": "sama", "bgt": "banget", "bgtt": "banget",
    "udh": "sudah", "udah": "sudah", "sdh": "sudah", "blm": "belum", "blum": "belum",
    "dpt": "dapat", "dapet": "dapat", "skrg": "sekarang", "skrng": "sekarang",
    "bkn": "bukan", "gmn": "bagaimana", "gimana": "bagaimana", "klo": "kalau", "kalo": "kalau",
    "kl": "kalau", "trs": "terus", "trus": "terus", "jg": "juga", "jga": "juga",
    "sgt": "sangat", "sngat": "sangat", "bgs": "bagus", "bgus": "bagus", "hrg": "harga",
    "brg": "barang", "brng": "barang", "plis": "tolong", "pls": "tolong",
    "makasih": "terima kasih", "makasi": "terima kasih", "mksh": "terima kasih",
    "thanks": "terima kasih", "thx": "terima kasih", "ok": "oke", "okay": "oke", "okey": "oke",
    "cs": "customer service", "respon": "respons", "responnya": "respons", "fast": "cepat",
    "recommended": "rekomendasi", "recomended": "rekomendasi", "reccomended": "rekomendasi",
    "ori": "original", "orig": "original", "kualitasnya": "kualitas",
    "kualiatas": "kualitas", "kwalitas": "kualitas",
}

NEGATIONS = [
    "tidak", "bukan", "belum", "jangan", "kurang", "sangat", "banget", "lebih",
    "paling", "bisa", "dapat", "ada", "akan", "sudah", "masih",
]

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"[@#]\w+")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
MULTISPACE_RE = re.compile(r"\s+")
REPEAT_RE = re.compile(r"(.)\1{2,}")


def load_stopwords():
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

    stopwords = set(StopWordRemoverFactory().get_stop_words())
    stopwords.difference_update(NEGATIONS)
    return stopwords


def basic_clean(text, stopwords):
    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    text = REPEAT_RE.sub(r"\1", text)
    text = MULTISPACE_RE.sub(" ", text).strip()
    tokens = []
    for word in text.split():
        word = SLANG.get(word, word)
        for part in word.split():
            if len(part) >= 2 and part not in stopwords:
                tokens.append(part)
    return tokens


_STEMMER = None


@lru_cache(maxsize=None)
def _stem_word(word):
    global _STEMMER
    if _STEMMER is None:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

        _STEMMER = StemmerFactory().create_stemmer()
    return _STEMMER.stem(word)


def stem_tokens(tokens, stem_map, stopwords):
    cleaned = []
    for word in tokens:
        stemmed = stem_map.get(word)
        if stemmed is None:
            stemmed = _stem_word(word)
            stem_map[word] = stemmed
        if stemmed and len(stemmed) >= 2 and stemmed not in stopwords:
            cleaned.append(stemmed)
    return cleaned


def preprocess_dataset(raw_file=RAW_FILE, out_file=OUT_FILE, stem_cache=STEM_CACHE_FILE):
    stopwords = load_stopwords()
    with open(raw_file, encoding="utf-8") as f:
        data = json.load(f)

    stem_map = {}
    if os.path.exists(stem_cache):
        with open(stem_cache, encoding="utf-8") as f:
            stem_map = json.load(f)

    rows = []
    for item in data:
        tokens = basic_clean(item["review"], stopwords)
        cleaned = stem_tokens(tokens, stem_map, stopwords)
        if not cleaned:
            continue
        rows.append({"teks_bersih": " ".join(cleaned), "sentimen": int(item["sentimen"])})

    df = pd.DataFrame(rows)
    df.to_csv(out_file, index=False)
    return df


if __name__ == "__main__":
    hasil = preprocess_dataset()
    print(hasil.shape)
    print(hasil["sentimen"].value_counts())
