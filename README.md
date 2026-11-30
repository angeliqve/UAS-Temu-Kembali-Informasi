---
title: Sistem Temu Kembali Informasi Berita
emoji: 📰
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Sistem Temu Kembali Informasi Berita Indonesia 2024

Proyek UAS Mata Kuliah **Sistem Temu Kembali Informasi (Information Retrieval)** — S1 Informatika, UPN "Veteran" Jakarta.

## Fitur Utama
1. **Text Preprocessing Bahasa Indonesia** (`src/preprocessing.py`):
   - Normalisasi teks (hapus URL, HTML, karakter non-alfabet)
   - Case folding
   - Tokenization
   - Stopword removal (Sastrawi + daftar stopword Indonesia)
   - Stemming Bahasa Indonesia (`PySastrawi` dengan memoization)
2. **Model Information Retrieval (From Scratch)** (`src/ir_models.py`):
   - **Boolean Retrieval**: mendukung operator `AND`, `OR`, `NOT`, dan tanda kurung `(...)`.
   - **Vector Space Model (VSM)**: pembobotan TF-IDF eksplisit dan perhitungan Cosine Similarity.
   - **Okapi BM25**: model ranking probabilistik sebagai pembanding VSM.
   - **Top-k Retrieval & Tie-breaking**: pilihan Top-5 / Top-10 dengan pemecahan skor seri secara deterministik.
3. **Evaluasi IR** (`src/evaluation.py`, `scripts/run_evaluation.py`):
   - `Precision@5`, `Precision@10`, `Recall@10`, `MAP`, dan `MRR`.
4. **Arsitektur Fullstack (FastAPI + Editorial Web UI)** (`backend/main.py`, `frontend/index.html`):
   - REST API (`/api/stats`, `/api/headlines`, `/api/search`) dengan validasi Pydantic.
   - Antarmuka portal berita editorial dengan highlight query, rincian bobot per term, dan simulasi live `Precision@5`.

## Struktur Direktori
```text
├── backend/
│   └── main.py                  # FastAPI server + static file mount untuk frontend
├── data/
│   ├── raw/                     # Dataset mentah Kaggle (di-ignore Git)
│   └── processed/               # Hasil cleaning & cache inverted index (index_bundle.pkl)
├── eval/
│   └── queries_sample.json      # 10 query pengujian berita Indonesia 2024
├── frontend/
│   └── index.html               # Antarmuka portal berita (HTML + CSS + Vanilla JS)
├── scripts/
│   ├── prepare_data.py          # Preprocessing & build index
│   └── run_evaluation.py        # Pooling & evaluasi model IR
├── src/
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── ir_models.py
│   └── preprocessing.py
├── tests/
│   └── test_ir_models.py
├── .gitignore
├── render.yaml
├── requirements.txt
└── README.md
```

## Cara Instalasi & Menjalankan Lokal

1. **Install dependensi**
   ```powershell
   pip install -r requirements.txt
   ```

2. **Siapkan dataset Kaggle** *(opsional jika `data/processed/index_bundle.pkl` sudah tersedia)*
   - Unduh dataset [`indonesian-news-dataset`](https://www.kaggle.com/datasets/iqbalmaulana/indonesian-news-dataset/data) dari Kaggle.
   - Letakkan file `data.csv` ke `data/raw/data.csv` (atau sesuaikan argumen `--input`).
   - Jalankan preprocessing & build Inverted Index:
     ```powershell
     python scripts/prepare_data.py --input data/raw/data.csv --max-docs 1000
     ```
     *(Untuk eksperimen perbandingan tanpa stemming, tambahkan `--no-stem`.)*

3. **Jalankan aplikasi (Backend + Frontend)**
   ```powershell
   python -m uvicorn backend.main:app --reload
   ```
   Buka di browser: **http://localhost:8000**

4. **Jalankan Evaluasi (10+ Query)**
   - Ekspor kandidat dokumen untuk *relevance judgment*:
     ```powershell
     python scripts/run_evaluation.py --export-pool
     ```
   - Isi kolom `relevant` (`1` = relevan, `0` = tidak relevan) di `eval/pooling_to_label.csv`, lalu simpan sebagai `eval/relevance_judgments.csv`.
   - Jalankan evaluasi metrik:
     ```powershell
     python scripts/run_evaluation.py
     ```

5. **Jalankan Unit Test**
   ```powershell
   python -m pytest -v
   ```

## Panduan Deploy (Render — 1 Service Gratis)
Karena `backend/main.py` sudah menyajikan `frontend/index.html` secara langsung di `/`, Anda cukup deploy **1 Web Service**:
1. Push repository ke GitHub (`data/raw/` otomatis diabaikan oleh `.gitignore`, pastikan `data/processed/index_bundle.pkl` ikut ter-commit).
2. Buat **New Web Service** di [Render](https://render.com) dan hubungkan ke repo GitHub.
3. Isi konfigurasi:
   - **Runtime**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
4. Klik **Deploy Web Service**.
