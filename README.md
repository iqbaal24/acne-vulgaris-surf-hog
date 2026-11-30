# Deteksi Acne Vulgaris — SURF + HOG + SVM

Aplikasi web untuk mengklasifikasikan citra kulit ke dalam tiga kelas —
**kulit normal**, **papula**, dan **pustula** — berdasarkan alur penelitian
*Analisis Kinerja Ekstraksi Fitur Speeded Up Robust Features (SURF) dan
Histogram of Oriented Gradients (HOG) pada Deteksi Acne Vulgaris*
(Amirul Luthfi, Mutiara Ali — Jurnal Andalas: Rekayasa dan Penerapan Teknologi,
Vol. 06 No. 01, 2026).

Arsitektur: **Django (template server-rendered)** → **modul ML in-process** →
**SQLite**. Inferensi berjalan di dalam proses Django tanpa service terpisah;
satu citra selesai dalam ratusan milidetik di CPU.

## Alur sistem

```
citra RGB
  → grayscale + resize 256×256 (bicubic | bilinear | lanczos3)
  → SURF: keypoint dari determinan Hessian, ambang det(H) ≥ 1000
  → ROI: kotak di sekitar keypoint terkuat pada skala halus
  → HOG: ROI dinormalisasi 64×64, 9 bin orientasi, cellsize 4 | 8 | 16 | 32
  → fusi fitur SURF (64) + HOG (+ ringkasan warna ROI)
  → SVM: kernel linear | polynomial | RBF
```

## Struktur

```
config/                 settings, urls, wsgi
detector/               models, forms, views, urls, templates
ml/
  surf.py               SURF (Fast Hessian + deskriptor Haar wavelet) dengan NumPy
  features.py           praproses, ROI, HOG, fusi fitur, similarity
  inference.py          predict() -> Prediction
  labels.py             daftar kelas + teks UI
  weights/              svm_surf_hog.joblib (tidak di-commit)
ml_training/
  prepare_dataset.py    susun 500/500/500 citra + split 80/20
  build_features.py     ekstraksi fitur paralel untuk seluruh dataset
  train_svm.py          grid 3 interpolasi × 4 cellsize × 3 kernel
  evaluate_similarity.py  similarity SURF/HOG terhadap transformasi CLAHE
  results/              grid.json, best.json, similarity.json
static/css/app.css      tampilan
templates/base.html
```

## Menjalankan

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python manage.py migrate
.venv/bin/python manage.py runserver
```

Buka http://127.0.0.1:8000/.

Model sudah dilatih dan bobotnya ada di `ml/weights/svm_surf_hog.joblib`
(tidak masuk git). Untuk melatih ulang dari nol:

```bash
# 1. dataset mentah ke ml_training/data/raw/{papule,pustule,normal_skin}/
.venv/bin/python ml_training/prepare_dataset.py
# 2. ekstraksi fitur (paralel, ±3 menit untuk 1.500 citra × 3 interpolasi)
.venv/bin/python ml_training/build_features.py --workers 6
# 3. grid search 72 konfigurasi + simpan model terbaik
.venv/bin/python ml_training/train_svm.py
# 4. similarity fitur terhadap CLAHE (opsional, untuk halaman Penelitian)
.venv/bin/python ml_training/evaluate_similarity.py --samples 300
# 5. pembanding MobileNetV2 + SVM (opsional, butuh bobot ONNX 14 MB)
.venv/bin/python ml_training/train_cnn.py
```

## Dataset

| Kelas | Label | Jumlah | Sumber |
|---|---|---|---|
| Non-acne / kulit normal | 0 | 500 | Kaggle *Skin Disease Detection Dataset*, kelas `Normal Skin` |
| Papula | 1 | 500 | Kaggle *Acne Dataset*, folder `Papules` |
| Pustula | 2 | 500 | Kaggle *Acne Dataset*, folder `Pustules` |

Pembagian 80% latih (1.200 citra) dan 20% uji (300 citra), stratified dengan
seed tetap. Citra normal dideduplikasi berdasarkan nama asli karena dataset
sumbernya menyertakan empat varian augmentasi per foto.

Data mentah tidak disimpan di repo (`ml_training/data/` di-ignore); skrip
`prepare_dataset.py` menyusun ulang manifest dari folder `raw/`.

## Hasil

Angka lengkap ada di halaman **Penelitian** di aplikasi (dibaca dari
`ml_training/results/*.json`), termasuk seluruh 72 kombinasi parameter, confusion
matrix, dan pembanding MobileNetV2.

Ringkasnya, pada dataset ini:

| Pendekatan | Uji 3 kelas | Uji biner (jerawat/tidak) |
|---|---|---|
| SURF + HOG (konfigurasi jurnal) | 64,00% | 96,33% |
| SURF + HOG + warna (model dipakai) | 72,67% | 96,33% |
| MobileNetV2 ImageNet + SVM | 70,33% | 100,00% |

- Kulit normal dikenali sempurna (100/100 data uji).
- Papula dan pustula **tidak dapat dipisahkan** secara andal: pertukarannya
  simetris (37 dan 34 kasus), dan tidak satu pun dari 12 varian fitur tambahan
  maupun embedding pra-latih berhasil menaikkannya.
- Karena itu aplikasi memakai dua keputusan: jerawat/tidak sebagai keputusan
  utama, dan nama jenis lesi hanya ditampilkan saat model benar-benar yakin
  (ambang 60%). Di bawah ambang itu hasilnya "jenis belum pasti".

Perbedaan angka dengan jurnal (93,33%) kemungkinan berasal dari versi dataset,
pemilihan citra, dan cara pembagian data — bukan dari perbedaan implementasi
tahapan. Semua angka di atas dilaporkan apa adanya.

## Tes

```bash
.venv/bin/python manage.py test detector
```

Sebelas tes menutup alur unggah (form, unggahan valid, halaman hasil, riwayat,
tiga kasus penolakan berkas, halaman penelitian) dan kontrak ekstraksi fitur
(dimensi blok SURF/HOG/warna, citra datar tanpa keypoint, batas nilai
similarity).

## Kontrak inferensi

```python
predict(image_path, mode="binary") -> Prediction(
    label="acne",                         # papule/pustule/non-acne/undetermined/acne
    confidence=0.96,
    probabilities={"non-acne": 0.04, "papule": 0.71, "pustule": 0.25},
    binary_label="acne",                  # keputusan utama, akurasi 96,33%
    binary_confidence=0.96,
    undetermined=False,                   # True saat papula/pustula terlalu dekat
    roi=[x1, y1, x2, y2],                 # koordinat citra asli
    keypoints=184,
    strongest=152161.0,
    annotated_image=BytesIO | None,
)
```

Selama `ml/weights/svm_surf_hog.joblib` belum ada, `predict()` mengembalikan
prediksi kosong dan seluruh alur web (unggah, simpan, hasil, riwayat) tetap
berjalan.

## Konfigurasi

Lihat `.env.example`. Semua nilai punya default yang aman untuk pengembangan.

| Variabel | Default | Keterangan |
|---|---|---|
| `DJANGO_DEBUG` | `True` | mode debug |
| `DJANGO_SECRET_KEY` | nilai dev | ganti sebelum deploy |
| `DJANGO_ALLOWED_HOSTS` | `localhost,127.0.0.1` | daftar host |
| `MAX_UPLOAD_SIZE_MB` | `5` | batas ukuran unggahan |
| `ML_WEIGHTS_FILENAME` | `svm_surf_hog.joblib` | nama bundle model |

## Catatan

- SURF di OpenCV hanya tersedia pada build dengan `OPENCV_ENABLE_NONFREE`,
  sehingga detektor dan deskriptornya diimplementasikan ulang dengan NumPy pada
  `ml/surf.py` (filter kotak pada integral image, ambang det(H) ≥ 1000 seperti
  jurnal).
- Aplikasi ini alat bantu penelitian, bukan diagnosis medis.
- `ml/weights/mobilenetv2-7.onnx` (14 MB) hanya dipakai oleh skrip pembanding
  `train_cnn.py`; aplikasi web tidak membutuhkannya.
