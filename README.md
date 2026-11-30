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
  → ROI: kotak di sekitar keypoint terkuat pada skala halus (hanya untuk
    menghitung fitur; model tidak melokalisasi lesi)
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
# 2. ekstraksi fitur (paralel, ±10 detik untuk 305 foto × 3 interpolasi)
.venv/bin/python ml_training/build_features.py --workers 6
# 3. grid search 72 konfigurasi + simpan model terbaik
.venv/bin/python ml_training/train_svm.py
# 4. similarity fitur terhadap CLAHE (opsional, untuk halaman Penelitian)
.venv/bin/python ml_training/evaluate_similarity.py --samples 300
# 5. pembanding MobileNetV2 + SVM (opsional, butuh bobot ONNX 14 MB)
.venv/bin/python ml_training/train_cnn.py
```

## Dataset

| Kelas | Label | Foto asli | Berkas | Sumber |
|---|---|---|---|---|
| Non-acne / kulit normal | 0 | 221 | 3.315 | Kaggle *Skin Disease Detection Dataset*, kelas `Normal Skin` |
| Papula | 1 | 40 | 621 | Kaggle *Acne Dataset* (`anshchauhan248`), folder `Papules` |
| Pustula | 2 | 44 | 584 | Kaggle *Acne Dataset* (`anshchauhan248`), folder `Pustules` |

Sumbernya adalah augmentation farm: `Papules` berisi 1.032 berkas dan `Pustules`
1.006 berkas yang berasal dari 44 dan 45 foto (maksimum 54 varian per foto), dan
split train/test/valid bawaan dataset memakai ulang foto yang sama. Karena itu
`prepare_dataset.py`:

1. memotong **semua** format akhiran augmentasi secara berulang
   (`.rf.<hash>`, `_0_8557`, `_aug3`) sampai nama tidak berubah lagi;
2. menyimpan satu berkas per foto asli;
3. membagi **seluruh grup foto**, tidak pernah per berkas, lalu memverifikasi
   tidak ada origin yang muncul di dua split.

Hasilnya 244 foto latih dan 61 foto uji (normal 44, papula 8, pustula 9).
Statistiknya ditulis ke `ml_training/data/dataset_stats.json` dan ditampilkan di
halaman Penelitian.

Data mentah tidak disimpan di repo (`ml_training/data/` di-ignore); skrip
`prepare_dataset.py` menyusun ulang manifest dari folder `raw/`.

## Hasil

Angka lengkap ada di halaman **Penelitian** di aplikasi (dibaca dari
`ml_training/results/*.json`), termasuk seluruh 72 kombinasi parameter, confusion
matrix, dan pembanding MobileNetV2.

**Dataset dihitung per foto asli, bukan per berkas.** Folder `Papules` berisi
1.032 berkas tetapi hanya **40 foto asli**, dan `Pustules` 1.006 berkas →
**44 foto asli** (satu foto sampai 54 varian augmentasi). Split bawaan dataset
memakai ulang foto yang sama di train/test/valid, jadi manifest di sini dibangun
dari satu berkas per foto dan dibagi per foto. Hasilnya 244 foto latih dan
**61 foto uji**, dengan 8 foto papula dan 9 foto pustula di data uji.

| Pendekatan | Uji 3 kelas | Uji biner (jerawat/tidak) |
|---|---|---|
| SURF + HOG (konfigurasi jurnal) | 77,05% | — |
| SURF + HOG + warna | 80,33% | 86,89% |
| **MobileNetV2 + SVM (dipakai aplikasi)** | **90,16%** | **98,36%** |

Lompatan dari 80,33% ke 90,16% datang dari dua hal, bukan dari menambah epoch:

1. **Augmentasi dipakai untuk latih.** Data latih naik dari 244 foto menjadi
   3.575 berkas (533 varian papula, 462 pustula, 2.655 normal), sementara data
   uji tetap satu berkas per foto yang tidak pernah dilihat model.
2. **`class_weight="balanced"`.** Tanpa ini, normal yang jadi 74% data latih
   membuat model menjawab "normal" untuk hampir semua citra.

Cross-validation 5-fold model SURF+HOG naik dari 79,02% ke 88,06% dengan
perlakuan yang sama.

- Kulit normal hampir sempurna (44/44 benar pada model CNN).
- Papula dan pustula **masih yang paling lemah**, tetapi jauh membaik dengan
  data latih yang benar: F1 66,67% untuk keduanya (sebelumnya 42,86% dan
  30,77%). Kesalahannya masih berimbang dua arah, jadi pemisahan sempurna belum
  tercapai — hanya 8 dan 9 foto uji untuk kelas ini.
- Karena itu aplikasi memakai dua keputusan: jerawat/tidak sebagai keputusan
  utama (98,36%), dan nama jenis lesi hanya ditampilkan saat model benar-benar
  yakin. Di bawah ambang itu hasilnya "belum dapat dipastikan".

**Batas kepercayaan.** Data uji hanya 61 foto. Satu kesalahan menggeser akurasi
±1,6 poin, dan untuk kelas papula/pustula ±11 poin. Cross-validation 5-fold pada
model terpakai memberi 79,02% ± 3,80%. Angka-angka ini tidak boleh dibaca
sebagai presisi di belakang koma.

Perbedaan angka dengan jurnal (93,33%) berasal dari perbedaan dataset dan cara
pembagian data. Semua angka di atas dilaporkan apa adanya.

## Penanda area (lingkaran)

Model klasifikasi tidak melokalisasi lesi, jadi penanda punya dua tahap:

1. **Deteksi bercak rapat.** Di kanvas 512 px, kanal a* CIELAB dikurangi
   latar Gaussian lebar, lalu dicari titik maksimum multi-skala
   (Laplacian-of-Gaussian) pada radius 4–20 px. Kandidat disaring dengan uji
   kontras (pusat vs cincin di sekelilingnya), kecerahan minimum, dan
   non-maximum suppression. Masker kulit membuang padding hitam, bayangan, dan
   tepi frame.
2. **Peringkat oleh CAM.** Peta aktivasi kelas (7×7 dari layer konvolusi
   terakhir) hanya dipakai untuk mengurutkan: bercak di area yang dianggap bukti
   oleh model digambar lebih dulu. CAM tidak menentukan posisi, karena satu
   selnya selebar sepertiga gambar.

Warnanya mengikuti jenis:

| Jenis | Warna | Arti |
|---|---|---|
| Papula | merah bata `#b23a2c` | lesi inflamasi padat |
| Pustula | kuning amber `#bf9126` | lesi dengan pusat purulen |
| Jerawat (jenis belum pasti) | merah bata `#b23a2c` | jerawat terdeteksi, tipe tidak dinamai |
| Kulit normal | tanpa lingkaran | tidak ada lesi untuk ditunjuk |

**Angka yang terukur.** Ambang detektor disetel dengan menyapu parameter pada
foto asli: pada 4 foto kulit normal hasilnya **0 bercak** di semua pengaturan
yang dipakai, sedangkan foto papula menghasilkan **4–10** bercak dan pustula
**0–6**. Pemeriksaan visual pada satu foto papula: 11 dari 11 lingkaran jatuh
pada bercak, 0 di kulit bersih.

**Batasnya.** Ini detektor heuristik, bukan model terlatih — dataset tidak
menyertakan anotasi bounding box. Yang dideteksi adalah *bercak merah yang
kompak*, yang mencakup jerawat aktif maupun bekas jerawat (makula). Jumlahnya
tidak boleh dibaca sebagai hitungan lesi klinis. Pada citra latih yang berupa
mosaik 2×2 (hasil augmentasi), detektor bisa meleset karena separuh frame bukan
kulit.

Model CAM memakai bobot linear dari model yang melayani prediksi (MobileNetV2 +
SVM), sehingga peringkatnya mengikuti keputusan yang sama dengan yang dilihat
pengguna. Untuk SVC tiga kelas, `coef_` berbentuk pairwise (ovo), jadi bobot
efektif per kelas dihitung dengan menjumlahkan pasangan yang memuat kelas itu
(mengikuti `decision_function` sklearn) — memakai `coef_[class_index]` langsung
menghasilkan peta nol dan tidak menggambar apa pun.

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
    binary_label="acne",                  # keputusan utama, akurasi uji 98,36%
    binary_confidence=0.96,
    undetermined=False,                   # True saat papula/pustula terlalu dekat
    roi=[x1, y1, x2, y2],                 # koordinat citra asli (diagnostik,
                                          # TIDAK digambar di UI)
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

## Batasan yang perlu diketahui

- **Penanda lingkaran adalah detektor heuristik, bukan model terlatih.** Ia
  menemukan bercak merah kompak (termasuk bekas jerawat), bukan lesi klinis.
  Dataset tidak punya anotasi bounding box, jadi tidak ada pelokalan terlatih.
- Keputusan klasifikasi memakai MobileNetV2 + SVM (90,16%). Model SURF+HOG dari
  jurnal tetap ada dan dapat dipakai dengan `ML_WEIGHTS_FILENAME=svm_surf_hog.joblib`.
- Jumlah keypoint adalah statistik ekstraksi fitur, bukan jumlah jerawat.
- Data uji hanya 61 foto; lihat bagian Hasil untuk batas kepercayaannya.
- Aplikasi ini alat bantu penelitian, bukan diagnosis medis.
- `ml/weights/mobilenetv2-7.onnx` (14 MB) hanya dipakai oleh skrip pembanding
  `train_cnn.py`; aplikasi web tidak membutuhkannya.
