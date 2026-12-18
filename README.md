# Klasifikasi Sentimen Ulasan E-Commerce Berbahasa Indonesia

**Nama:** M Reza Al Qhalil  
**NIM:** 24146026

## Deskripsi

Proyek ini melakukan klasifikasi sentimen pada ulasan e-commerce berbahasa Indonesia menggunakan pendekatan machine learning. Data teks diekstraksi fiturnya dengan TF-IDF, kemudian diklasifikasikan menggunakan tiga model: Naive Bayes, Logistic Regression, dan Linear SVM. Performa setiap model dibandingkan menggunakan Accuracy, Precision, Recall, dan F1-Score (rata-rata macro) serta Confusion Matrix.

## Dataset

Dataset yang digunakan sama dengan Tugas 2, yaitu `labeledReview.datasetFix.json` yang berisi **11.606 ulasan** produk e-commerce berbahasa Indonesia (Shopee, Tokopedia, Lazada, Bukalapak, Blibli, Zalora). Setiap ulasan berlabel sentimen biner:

- `1` = positif (5.803 ulasan)
- `0` = negatif (5.803 ulasan)

Dataset ini tidak memiliki kelas netral (hanya positif dan negatif).

## Preprocessing (sama dengan Tugas 2)

Preprocessing dilakukan oleh `preprocessing.py` dan menghasilkan `hasil_preprocessing.csv` dengan kolom `teks_bersih` dan `sentimen`. Tahapannya:

1. Case folding (mengubah menjadi huruf kecil).
2. Menghapus URL, mention/hashtag, angka, tanda baca, dan karakter non-huruf.
3. Normalisasi kata tidak baku (slang) dan pengulangan huruf berlebihan.
4. Tokenisasi.
5. Stopword removal menggunakan Sastrawi (kata negasi tetap dipertahankan).
6. Stemming menggunakan Sastrawi.

Setelah preprocessing, diperoleh **11.596** ulasan dengan teks bersih (10 ulasan kosong karena seluruh katanya merupakan stopword).

Untuk menjalankan ulang preprocessing dari data mentah:

```bash
python preprocessing.py
```

## Alur Pengerjaan

1. Memuat data hasil preprocessing Tugas 2 (`hasil_preprocessing.csv`).
2. Membagi data: 80% training (9.276) dan 20% testing (2.320) dengan stratifikasi label.
3. Ekstraksi fitur TF-IDF (`fit` hanya pada data training untuk mencegah data leakage).
4. Melatih dan mengevaluasi model Naive Bayes, Logistic Regression, dan Linear SVM.
5. Menampilkan Classification Report dan Confusion Matrix setiap model.
6. Membandingkan performa model dalam tabel dan grafik batang.

## Hasil

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Logistic Regression | 0.8836 | 0.8840 | 0.8836 | 0.8836 |
| SVM | 0.8810 | 0.8813 | 0.8810 | 0.8810 |
| Naive Bayes | 0.8621 | 0.8623 | 0.8621 | 0.8620 |

Model terbaik berdasarkan F1-Score: **Logistic Regression**.

## Cara Menjalankan

1. Pastikan Python 3 dan library berikut terpasang:

```bash
pip install pandas matplotlib scikit-learn PySastrawi
```

2. Buka dan jalankan notebook `klasifikasi_sentimen.ipynb` melalui Jupyter Notebook, JupyterLab, atau VS Code (Run All Cells).

## Struktur Proyek

```text
Klasifikasi_Sentimen/
├── klasifikasi_sentimen.ipynb   # Notebook utama
├── labeledReview.datasetFix.json # Dataset mentah (11.606 ulasan)
├── preprocessing.py              # Script preprocessing Tugas 2
├── stem_map.json                 # Cache hasil stemming Sastrawi
├── hasil_preprocessing.csv       # Dataset hasil preprocessing (11.596 baris)
└── README.md
```
