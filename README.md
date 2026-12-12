# AcneVision — Deteksi Acne Vulgaris (SURF + HOG + SVM)

Aplikasi web berbasis **Django** untuk mengklasifikasikan citra kulit ke dalam tiga kelas — **kulit normal**, **papula**, dan **pustula** — menggunakan *pipeline* pengolahan citra klasik (non-deep learning) berdasarkan penelitian:

> *Analisis Kinerja Ekstraksi Fitur Speeded Up Robust Features (SURF) dan Histogram of Oriented Gradients (HOG) pada Deteksi Acne Vulgaris*  
> (Amirul Luthfi & Mutiara Ali — *Jurnal Andalas: Rekayasa dan Penerapan Teknologi*, Vol. 06 No. 01, 2026)

Arsitektur: **Django (server-rendered templates)** → **modul ML in-process (`SURF + HOG + warna + SVM`)** → **SQLite**. Inferensi berjalan langsung di CPU tanpa PyTorch, TensorFlow, maupun ONNX Runtime.

**Demo live:** <https://acnevision.onrender.com> — container Django di Render
(tier gratis, jadi kunjungan pertama setelah idle bisa menunggu ±1 menit dan
satu prediksi ±15 detik; lihat [`DEPLOY.md`](DEPLOY.md)).

---

## Alur Sistem

```
citra RGB (unggah berkas / kamera langsung + crop area kulit)
  → grayscale + resize 256×256 (bicubic | bilinear | lanczos3)
  → SURF: keypoint dari determinan Hessian, ambang det(H) ≥ 1000 (64 fitur deskriptor)
  → ROI: kotak di sekitar keypoint terkuat pada skala halus (model yang
    dilayani merata-ratakan blok fitur dari 3 keypoint terkuat)
  → HOG: ROI dinormalisasi 64×64, 9 bin orientasi, cellsize 4 | 8 | 16 | 32
  → fusi fitur SURF (64) + HOG (1.764 pada 8×8) + ringkasan warna ROI (10) = 1.838 fitur
  → SVM: kernel linear | polynomial | RBF
  → penanda area: detektor bercak kemerahan klasik CIELAB + Laplacian-of-Gaussian (ml/lesions.py)
```

---

## Fitur Aplikasi Web

1. **Beranda (`/`):**
   - Hero video dengan ringkasan metode, chip tiga kelas, statistik model, dan alur penggunaan tiga langkah.
   - Ringkasan alur pemrosesan citra (SURF → HOG + warna → SVM), penjelasan tiga kelas, deteksi terakhir, dan ajakan mulai skrining.
2. **Deteksi (`/deteksi/`):**
   - Dual input: **Unggah Berkas** (*drag & drop* JPG/PNG/WEBP, maks 5 MB) dan **Kamera Langsung** (WebRTC).
   - **Preview & Crop Interaktif:** Potong langsung area kulit/jerawat di browser sebelum dikirim ke model (mengurangi gangguan fitur tepi seperti hidung, bibir, rambut, atau teks).
   - Pilihan mode klasifikasi **3 kelas** (*normal / papula / pustula*) atau **2 kelas** (*jerawat / tidak*).
3. **Hasil (`/detections/<id>/`):**
   - Tampilan 2 kolom dengan *toggle* **Penanda Lesi / Foto Asli**, keputusan utama (biner), rincian probabilitas kelas, statistik keypoint SURF & waktu inferensi, tindak lanjut, serta tombol hapus.
4. **Riwayat (`/riwayat/`):**
   - Daftar 50 pemindaian terakhir beserta ringkasan statistik, tombol lihat detail, hapus per item, dan hapus semua.
5. **Penelitian (`/penelitian/`):**
   - Menampilkan statistik dataset, tabel evaluasi 72 kombinasi parameter (`grid.json`), metrik model terbaik (`best.json`), *confusion matrix*, dan uji *similarity* CLAHE (`similarity.json`).
   - Dua grafik yang dirender sebagai SVG langsung dari `grid.json`/`best.json` (tanpa JavaScript charting): kurva akurasi uji terhadap ukuran sel HOG per kernel SVM (dua panel, satu skala sumbu-Y), dan sebaran akurasi latih vs uji seluruh konfigurasi. Angka cross-validation tetap tampil sebagai metrik di kartu model terbaik; versi cetak semua gambar untuk laporan dibangkitkan oleh `ml_training/make_figures.py` ke `docs/figures/`.
6. **Tentang (`/tentang/`):**
   - Latar belakang, cara kerja pipeline klasik, penjelasan tiga kelas, dan rujukan jurnal.

---

## Struktur Direktori

```
config/                 settings, urls, wsgi
detector/               models, forms, views, context, urls, tests, templates
ml/
  surf.py               SURF (Fast Hessian + deskriptor Haar wavelet) dengan NumPy
  features.py           praproses, ROI, HOG, ringkasan warna, fusi fitur, similarity
  lesions.py            detektor bercak kemerahan klasik (CIELAB + LoG)
  cam.py                penggambaran kotak penanda & legenda warna
  inference.py          predict() -> Prediction
  labels.py             daftar kelas, deskripsi & saran UI
  weights/              svm_surf_hog.joblib
ml_training/
  prepare_dataset.py    susun manifest train/test (split 80/20 per foto asli)
  build_features.py     ekstraksi fitur paralel untuk seluruh dataset
  train_svm.py          grid search 72 konfigurasi + simpan model terbaik
  evaluate_similarity.py  similarity fitur terhadap transformasi CLAHE
  make_figures.py       gambar statistik untuk laporan (matplotlib) -> docs/figures/
  results/              best.json, grid.json, similarity.json
docs/
  README.md             daftar gambar laporan + keterangan gambar (caption)
  figures/              PNG 150 dpi, dibangkitkan oleh ml_training/make_figures.py
static/css/app.css      desain Clean Clinical Modern
templates/base.html     layout utama & navigasi
```

---

## Menjalankan Aplikasi

### Windows (PowerShell)
```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe manage.py migrate
.venv\Scripts\python.exe manage.py runserver
```

### Linux / macOS
```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python manage.py migrate
.venv/bin/python manage.py runserver
```

Buka `http://127.0.0.1:8000/` di browser.

---

## Melatih Ulang Model (Opsional)

Bobot model sudah tersedia di `ml/weights/svm_surf_hog.joblib`. Jika ingin melatih ulang dari awal:

1. Taruh gambar dataset mentah ke:
   - `ml_training/data/raw/normal_skin/train/`
   - `ml_training/data/raw/papule/train/`
   - `ml_training/data/raw/pustule/train/`
2. Jalankan pipeline training (PowerShell):
   ```powershell
   .venv\Scripts\python.exe ml_training/prepare_dataset.py
   .venv\Scripts\python.exe ml_training/build_features.py --workers 6
   .venv\Scripts\python.exe ml_training/train_svm.py
   .venv\Scripts\python.exe ml_training/evaluate_similarity.py --samples 300
   ```

---

## Dataset & Pencegahan *Data Leakage*

| Kelas | Label | Foto asli | Berkas mentah | Latih (dengan augmentasi) | Uji (1 file/foto) | Sumber |
|---|---|---|---|---|---|---|
| Non-acne / kulit normal | 0 | 221 | 3.315 | 177 foto (2.655 berkas) | 44 | Kaggle *Skin Disease Detection Dataset* (`Normal Skin`) |
| Papula | 1 | 40 | 621 | 32 foto (458 berkas) | 8 | Kaggle *Acne Dataset* (`anshchauhan248`, `Papules`) |
| Pustula | 2 | 44 | 584 | 35 foto (462 berkas) | 9 | Kaggle *Acne Dataset* (`anshchauhan248`, `Pustules`) |

Karena dataset Kaggle berisi puluhan varian augmentasi per foto asli, `prepare_dataset.py` mengelompokkan seluruh berkas berdasarkan foto aslinya lalu membagi **80% foto asli untuk latih** dan **20% foto asli untuk uji** (0 foto berbagi antara split latih dan uji).

---

## Hasil Evaluasi

| Konfigurasi | Uji 3 Kelas | 5-Fold CV | Uji Biner (Jerawat/Tidak) |
|---|---|---|---|
| Reproduksi jurnal, ROI 1 keypoint (`bicubic`, `8×8`, `polynomial`) | **77,05%** | — | — |
| Reproduksi jurnal, ROI 1 keypoint (`bicubic`, `8×8`, `rbf`) + warna | **80,33%** | **88,06% ± 0,87%** | **86,89%** |
| **Model yang dilayani: ROI 3 keypoint (`bilinear`, `16×16`, `linear`)** | **86,89%** | **88,12% ± 0,90%** | **93,44%** |

Dua baris pertama adalah reproduksi apa adanya (ROI satu keypoint, seperti
jurnal). Baris ketiga adalah ekstensi yang sekarang dilayani aplikasi: blok SURF,
HOG dan warna dirata-ratakan dari tiga keypoint terkuat, sehingga ROI tidak lagi
bergantung pada satu titik yang bisa jatuh di tepi lesi. Uji biner memakai SVC
khusus jerawat-vs-normal, bukan penjumlahan probabilitas dua kelas jerawat
(`ml/inference.py`). Grid 72 konfigurasi di halaman **Penelitian** dihitung
dengan pipeline ekstensi ini, jadi angka `best.json` dan tabel grid konsisten.

---

## Pengujian Otomatis

```powershell
.venv\Scripts\python.exe manage.py test
```

Tiga puluh lima unit test memverifikasi alur unggah, validasi berkas, halaman hasil, riwayat (termasuk hapus item & hapus semua), halaman penelitian (termasuk geometri kurva akurasi dan penanda model terbaik), halaman tentang, kontrak ekstraksi fitur SURF/HOG, aturan penamaan kelas, dan penanganan kegagalan inferensi.

---

## Konfigurasi (`.env.example`)

| Variabel | Default | Keterangan |
|---|---|---|
| `DJANGO_DEBUG` | `True` | mode debug |
| `DJANGO_SECRET_KEY` | nilai dev | ganti sebelum deploy |
| `DJANGO_ALLOWED_HOSTS` | `localhost,127.0.0.1` | daftar host |
| `DJANGO_CSRF_TRUSTED_ORIGINS` | domain platform | origin HTTPS untuk CSRF |
| `DJANGO_DATABASE_PATH` | `db.sqlite3` | pindahkan DB ke volume persisten |
| `DJANGO_MEDIA_ROOT` | `media/` | pindahkan unggahan ke volume persisten |
| `MAX_UPLOAD_SIZE_MB` | `5` | batas ukuran unggahan |
| `ML_WEIGHTS_FILENAME` | `svm_surf_hog.joblib` | nama bundle model di `ml/weights/` |

---

## Deploy

Aplikasi sudah berbentuk container (`Dockerfile` + `entrypoint.sh`: migrate →
collectstatic → gunicorn). Jalur gratis tanpa kartu: **Render** lewat
`render.yaml` (import blueprint, ±5 menit). Detail batasan (0.1 CPU berarti
prediksi 20–40 detik, SQLite & media sementara) dan alternatif yang lebih cepat
(Cloud Run, Oracle Always Free, HF Spaces) ada di [`DEPLOY.md`](DEPLOY.md).

## Batasan

- Aplikasi ini adalah alat bantu penelitian/skrining dini, bukan diagnosis medis.
- Penanda area lesi (`ml/lesions.py`) merupakan detektor bercak kemerahan heuristik berbasis ruang warna CIELAB, bukan detektor bounding box terlatih.
- Foto input sebaiknya berupa *close-up* area kulit agar keypoint SURF dan kotak ROI fokus pada lesi, bukan tepi hidung, bibir, atau rambut.
- **Foto makro ekstrem bisa salah disebut normal.** Model dilatih pada foto area kulit yang lebih lebar; pada uji internal, 5 dari 12 foto jerawat berubah menjadi "normal" ketika di-crop 40%. Augmentasi crop/zoom memperbaiki sisi itu (recall close-up 53% &rarr; 65%) tetapi menurunkan akurasi pada data uji asli (86,9% &rarr; 77,1%), jadi tidak dipakai. Halaman hasil kini menampilkan peringatan bila detektor bercak menemukan banyak kandidat sementara classifier menilai normal.
- **Kotak penanda adalah kandidat bercak, bukan jerawat.** Detektor heuristik CIELAB ikut menandai bibir, cuping hidung, dan bayangan. Karena itu label legendanya "Kandidat bercak", dan bila kandidat mencapai 18 sementara classifier bilang normal, keputusan ditampilkan sebagai "Sinyal bertentangan" (bukan "Tidak berjerawat"). Ambang 18 dipilih dari data uji: menandai 2/44 foto normal dan menyelamatkan 4/17 foto jerawat dari vonis normal yang salah.
- **Sensitivitas detektor diukur pada anotasi acne04.** Pada 142 foto uji acne04 (1.737 lesi berlabel), setelan lama (ambang 5,0 · kontras 5,0 · maksimal 24 kotak) hanya memulihkan 12,6% lesi berlabel dan menaruh 9,8 kotak per foto; setelan sekarang (ambang 3,0 · kontras 3,0 · maksimal 48 kotak · radius diambil dari skala terbesar yang mendekati puncak) memulihkan 36,1% lesi dengan 16,8 kotak per foto dan ukuran kotak yang sesuai anotasi (median radius 8 px pada kanvas 512, anotasi 15–36 px). Sekitar 27% kotak jatuh di dalam kotak lesi berlabel — sisanya bercak merah yang tidak dianotasi, jadi angka ini batas bawah presisi, bukan akurasi. Kandidat juga wajib berada di dalam masker kulit agar tepi rambut/rahang tidak ikut ditandai.
