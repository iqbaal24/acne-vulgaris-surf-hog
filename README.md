# Deteksi Acne Vulgaris — YOLO + SVM

Aplikasi web yang **menemukan letak setiap jerawat** (bounding box), **menamai
jenisnya**, dan **memutuskan apakah foto ini berjerawat** sama sekali.

Dua model, dua pertanyaan:

| Model | Pertanyaan | Keluaran |
|---|---|---|
| **YOLOv8n** (`ml_training/train_yolo.py`) | Di mana lesinya, dan jenis apa? | Satu kotak per lesi + label papula / pustula / nodul-kista / komedo |
| **MobileNetV2 + SVM** (`ml_training/train_cnn.py`) | Foto ini berjerawat atau tidak? | Keputusan biner, akurasi uji 98,36% |

Pemisahan ini disengaja. Detektor menilai **tiap lesi** pada pikselnya sendiri,
sehingga penamaan jenis jauh lebih bisa dipertanggungjawabkan daripada satu
suara untuk seluruh citra. Klasifier menilai **seluruh citra**, yang merupakan
pertanyaan yang memang lebih mudah dan karena itu lebih akurat.

Aplikasi juga memuat reproduksi jurnal asli — SURF + HOG + SVM, 80,33% — yang
dapat dipilih lewat `ML_WEIGHTS_FILENAME` dan diukur di halaman **Penelitian**.

Arsitektur: **Django (template server-rendered)** → **modul ML in-process** →
**SQLite**. Kedua model dijalankan lewat ONNX Runtime di CPU; proses web tidak
membutuhkan torch maupun ultralytics.

## Alur sistem

```
citra unggahan
├── detektor (ml/yolo.py)
│     → letterbox ke 320×320 (rasio dijaga, padding 114)
│     → YOLOv8n ONNX: 4 kelas lesi
│     → decode + NMS per kelas
│     → kotak dalam koordinat piksel unggahan
│
└── klasifier (ml/inference.py)
      → resize 224×224 + normalisasi ImageNet
      → MobileNetV2 (ONNX) → vektor 1.280 dimensi
      → SVM linear → non-acne / papule / pustule
      → keputusan biner: papule + pustule ≥ 0,5

gabungan
  → label akhir = jenis lesi terbanyak dari detektor
                  (atau hasil SVM bila detektor tidak menemukan lesi)
  → kotak digambar, masing-masing berwarna sesuai jenisnya
```

## Struktur

```
config/                 settings, urls, wsgi
detector/               models, forms, views, urls, templates
ml/
  yolo.py               detektor lesi: letterbox, decode, NMS, ONNX Runtime
  inference.py          predict() -> Prediction (kotak + klasifikasi)
  surf.py               SURF (Fast Hessian + deskriptor Haar wavelet) dengan NumPy
  features.py           praproses, ROI, HOG, fusi fitur, similarity
  cam.py                peta aktivasi kelas + penggambaran kotak
  lesions.py            detektor bercak heuristik (cadangan bila YOLO absen)
  labels.py             daftar kelas + teks UI
  weights/              yolo_lesions.onnx, svm_cnn.joblib (tidak di-commit)
ml_training/
  train_yolo.py         latih YOLOv8n, ekspor ONNX + sidecar JSON
  export_detector.py    evaluasi split test + ekspor ke ml/weights (satu langkah)
  verify_detector.py    uji bolak-balik ekspor ONNX lewat ml/yolo.py
  smoke_app.py          unggah foto nyata lewat Django, cetak hasil yang dilihat user
  dataset_config.py     tulis acne04.yaml dengan path absolut sesuai mesin ini
  colab_train_yolo.ipynb  notebook Colab: latih 640 px di GPU, unduh hasilnya
  bench_yolo.py         ukur biaya epoch di CPU ini sebelum menentukan anggaran
  prepare_dataset.py    susun 500/500/500 citra + split 80/20
  build_features.py     ekstraksi fitur paralel untuk seluruh dataset
  train_svm.py          grid 3 interpolasi × 4 cellsize × 3 kernel
  train_cnn.py          MobileNetV2 + SVM (backend yang melayani klasifikasi)
  evaluate_similarity.py  similarity SURF/HOG terhadap transformasi CLAHE
  data/acne04.yaml      konfigurasi dataset detektor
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

`requirements.txt` hanya berisi yang diimpor proses web. Untuk melatih, pakai
lingkungan terpisah karena torch + ultralytics ±1,5 GB:

```bash
python3.12 -m venv .venv-yolo
.venv-yolo/bin/pip install -r requirements-training.txt
```

### Melatih detektor YOLO

Dataset butuh kredensial Kaggle (`~/.kaggle/kaggle.json` atau
`~/.kaggle/access_token`):

```bash
# 1. unduh 3.398 gambar ber-anotasi (45.012 bounding box)
.venv-yolo/bin/kaggle datasets download \
    -d walkervs/acne04-detection-v5i-yolov11 --unzip \
    -p ml_training/data/yolo-acne04

# 2. ukur biaya epoch di mesin ini sebelum menentukan anggaran
.venv-yolo/bin/python ml_training/bench_yolo.py

# 3. latih + ekspor ke ml/weights/yolo_lesions.onnx
.venv-yolo/bin/python ml_training/train_yolo.py --hours 3.5

# 4. pastikan ekspor ONNX cocok dengan ml/yolo.py
.venv-yolo/bin/python ml_training/verify_detector.py
```

`--hours` adalah batas waktu nyata, bukan jumlah epoch. Di mesin uji (Ryzen 5
PRO 2500U, 8 thread, tanpa GPU) satu epoch 2.973 gambar pada `imgsz=320`,
batch 32, `cache=ram` memakan **±14 menit**; `--hours 3.5` menghasilkan sekitar
15 epoch dan checkpoint terbaik yang tersedia disimpan.

Sebelum menjalankan training panjang, uji dulu pipeline-nya dalam satu menit:

```bash
.venv-yolo/bin/python ml_training/train_yolo.py \
    --fraction 0.03 --epochs 1 --hours 0 --name smoke_check --no-export
```

### Melatih di Colab (GPU) — untuk hasil yang layak

Model CPU di atas berhenti di mAP@50 0,146 karena lesi hanya puluhan piksel pada
`imgsz=320`. GPU mengubah anggaran itu sepenuhnya: `imgsz=640` dengan 100 epoch
di T4 memakan 3–6 jam, bukan berhari-hari.

Buka notebook yang sudah disiapkan:

```
ml_training/colab_train_yolo.ipynb
```

atau langsung dari GitHub:

```
https://colab.research.google.com/github/iqbaal24/acne-vulgaris-surf-hog/blob/main/ml_training/colab_train_yolo.ipynb
```

Isinya: cek GPU → clone repo → install `requirements-training.txt` → token
Kaggle lewat `getpass` → unduh dataset → latih `imgsz=640 --epochs 100 --hours 0`
→ evaluasi test + ekspor ONNX → unduh tiga file hasil. Bagian terakhir
menjelaskan cara memasangnya ke repo lokal dan memverifikasinya.

Dua hal yang sengaja diatur berbeda di Colab:

- **`--hours 0`**, bukan batas waktu. Jadwal LR dibangun dari jumlah epoch, jadi
  run yang dipotong menyimpan checkpoint terbaik tetapi berhenti dengan LR masih
  tinggi. Terukur: run 8 epoch dipotong di 3,5 jam mencapai mAP@50 0,117,
  sedangkan run 9 epoch yang dibiarkan selesai mencapai 0,164 pada data yang sama.
- **`--cache ram` dengan `--batch 32`**. Cache 640 px memakan ±4 GB RAM (Colab
  punya 12,7 GB); batch 32 muat di T4 16 GB. Turunkan ke 16 bila CUDA OOM.

### Melatih klasifier

```bash
# dataset mentah ke ml_training/data/raw/{papule,pustule,normal_skin}/
.venv/bin/python ml_training/prepare_dataset.py
.venv/bin/python ml_training/build_features.py --workers 6
.venv/bin/python ml_training/train_svm.py
.venv/bin/python ml_training/evaluate_similarity.py --samples 300
.venv/bin/python ml_training/train_cnn.py
```

## Dataset detektor

Kaggle `walkervs/acne04-detection-v5i-yolov11` — ekspor Roboflow dari ACNE04
dengan anotasi tingkat lesi (CC BY 4.0). Semua gambar 640×640.

| Split | Gambar | Bounding box | Rata-rata kotak/gambar |
|---|---|---|---|
| train | 2.973 | 39.850 | 13,4 |
| valid | 283 | 3.425 | 12,1 |
| test | 142 | 1.737 | 12,2 |

Sebaran kelas di train: nodul/kista 17.102, pustula 11.129, papula 9.604,
komedo 2.015. Hanya 6 gambar latih tanpa anotasi.

Kelas mengikuti pengelompokan dermatologi (skala GEA), karena itu papula dan
pustula dipisah sedangkan whitehead dan blackhead digabung.

## Dataset klasifier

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

### Klasifikasi (seluruh citra)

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

### Deteksi lesi (YOLOv8n)

Model: `yolov8n`, `imgsz=320`, batch 32, `cache=ram`, 11 epoch, warm-start dari
checkpoint 8 epoch sebelumnya. Diukur di split **test** (142 gambar, 1.737 kotak)
oleh `ml_training/export_detector.py`, yang menulis `ml_training/results/yolo.json`
dari checkpoint yang sama dengan ONNX yang dilayani aplikasi:

| Metrik | Nilai |
|---|---|
| mAP@50 | **0,146** |
| mAP@50&ndash;95 | **0,041** |
| Precision | 0,221 |
| Recall | 0,226 |

Per jenis lesi (mAP@50&ndash;95): pustula 0,064, komedo 0,053, nodul/kista 0,031,
papula 0,016.

**Ini angka rendah, dan penyebabnya terukur, bukan tebakan.** Lesi pada dataset
ini berukuran puluhan piksel pada citra 640&times;640. Pada `imgsz=320` ukurannya
menjadi separuh, sehingga banyak lesi hanya menempati 1&ndash;2 sel grid detektor.
Model 11 epoch di CPU juga jauh dari konvergen; run pertama berhenti di mAP@50
0,117, dan run kedua dengan jadwal LR yang benar (cosine sampai selesai) naik ke
0,164 pada validasi.

**Ambang keyakinan disetel dari pengukuran, bukan dari default.** Ultralytics
memakai 0,25; pada model ini ambang itu membuang hampir semua lesi. Disapu pada
40 foto uji dengan pencocokan IoU &ge; 0,30:

| Ambang | Precision | Recall | F1 |
|---|---|---|---|
| 0,03 | 0,270 | 0,750 | 0,397 |
| 0,05 | 0,360 | 0,670 | 0,469 |
| 0,08 | 0,438 | 0,530 | 0,480 |
| **0,10 (dipakai)** | **0,495** | **0,460** | **0,477** |
| 0,15 | 0,635 | 0,330 | 0,434 |
| 0,25 | 0,900 | 0,090 | 0,164 |

F1 datar antara 0,08 dan 0,10 lalu jatuh di atas 0,15, jadi 0,10 dipakai.

**Akurasi penamaan jenis saat lesi berhasil ditemukan: 0,478.** Artinya separuh
kotak membawa jenis yang salah. Ini konsisten dengan hasil klasifier lama, yang
juga tidak mampu memisahkan papula dari pustula secara meyakinkan.

**Yang bisa memperbaiki, dengan biaya terukur.** Resolusi lebih tinggi adalah
tuas utamanya: pada `imgsz=512` biayanya &plusmn;36 menit/epoch di mesin ini
(CPU 8 thread), `imgsz=640` &plusmn;55 menit/epoch. Dengan GPU, 100 epoch pada
`imgsz=640` adalah jalur yang wajar dan akan mengubah angka ini secara berarti.


## Penanda: kotak per lesi

Setiap lesi yang lolos ambang keyakinan detektor (0,25) digambar sebagai kotak
pada foto asli, dalam koordinat piksel unggahan.

| Jenis | Warna | Arti |
|---|---|---|
| Papula | merah bata `#b23a2c` | lesi inflamasi padat tanpa nanah |
| Pustula | kuning amber `#bf9126` | lesi inflamasi dengan pusat purulen |
| Nodul / kista | plum `#7d3f98` | lesi lebih dalam dan lebih besar |
| Komedo | slate `#4a6d8c` | whitehead / blackhead, non-inflamasi |
| Jerawat (jenis belum pasti) | merah bata `#b23a2c` | lesi terdeteksi, tipe tidak dinamai |

Warna mengikuti **masing-masing lesi**, jadi satu foto bisa memuat beberapa warna
sekaligus — berbeda dengan penanda lama yang mewarnai semua lingkaran dengan satu
warna keputusan.

**Cadangan heuristik.** Bila `ml/weights/yolo_lesions.onnx` belum ada, aplikasi
memakai detektor bercak merah di `ml/lesions.py` (kanal a\* CIELAB dikurangi latar
Gaussian, dicari titik maksimum multi-skala Laplacian-of-Gaussian). Detektor itu
tidak mengenal jenis lesi, sehingga semua kotaknya berlabel "jerawat" dan
halaman hasil menyebut sumber kotaknya secara eksplisit.

**Batasnya.** Detektor belajar dari anotasi Roboflow, bukan dari dermatolog.
Pada citra latih yang berupa mosaik augmentasi, sebagian kotak bisa meleset
karena separuh frame bukan kulit. Jumlah kotak tidak boleh dibaca sebagai
hitungan lesi klinis.

## Tes

```bash
.venv/bin/python manage.py test detector
```

Tujuh belas tes menutup alur unggah (form, unggahan valid, halaman hasil, riwayat,
tiga kasus penolakan berkas, halaman penelitian), kontrak ekstraksi fitur
(dimensi blok SURF/HOG/warna, citra datar tanpa keypoint, batas nilai
similarity), kontrak pascaproses detektor (letterbox menjaga rasio dan padding,
NMS meruntuhkan kotak yang tumpang tindih, hitungan per jenis terurut menurut
frekuensi), dan aturan penamaan jenis (jenis hanya dinamai bila ada kotak;
jenis terbanyak yang menang).

## Kontrak inferensi

```python
predict(image_path, mode="three") -> Prediction(
    label="papule",                       # papule/pustule/nodule/comedone/
                                          # acne/non-acne/undetermined
    confidence=0.96,
    probabilities={"non-acne": 0.04, "papule": 0.71, "pustule": 0.25},
    binary_label="acne",                  # keputusan utama, akurasi uji 98,36%
    binary_confidence=0.96,
    undetermined=False,                   # True saat papula/pustula terlalu dekat
    lesions=[                             # satu entri per lesi, piksel unggahan
        {"label": "papule", "confidence": 0.81, "box": [x1, y1, x2, y2]},
    ],
    lesion_counts=[                       # untuk legenda
        {"label": "papule", "name": "Papula", "count": 3, "color": "#b23a2c"},
    ],
    detector="yolo",                      # "yolo" | "heuristic" | "none"
    roi=[x1, y1, x2, y2],                 # koordinat citra asli (diagnostik)
    keypoints=184,
    strongest=152161.0,
    annotated_image=BytesIO | None,
)
```

Selama `ml/weights/svm_cnn.joblib` belum ada, `predict()` tetap mengembalikan
kotak dari detektor dan seluruh alur web (unggah, simpan, hasil, riwayat) tetap
berjalan.

## Konfigurasi

Lihat `.env.example`. Semua nilai punya default yang aman untuk pengembangan.

| Variabel | Default | Keterangan |
|---|---|---|
| `DJANGO_DEBUG` | `True` | mode debug |
| `DJANGO_SECRET_KEY` | nilai dev | ganti sebelum deploy |
| `DJANGO_ALLOWED_HOSTS` | `localhost,127.0.0.1` | daftar host |
| `MAX_UPLOAD_SIZE_MB` | `5` | batas ukuran unggahan |
| `ML_WEIGHTS_FILENAME` | `svm_cnn.joblib` | nama bundle klasifier |

`ML_YOLO_MODEL` (path detektor) diatur di `config/settings.py`, bukan lewat env,
karena nama berkasnya harus berpasangan dengan sidecar `.json` hasil ekspor.

## Catatan

- SURF di OpenCV hanya tersedia pada build dengan `OPENCV_ENABLE_NONFREE`,
  sehingga detektor dan deskriptornya diimplementasikan ulang dengan NumPy pada
  `ml/surf.py` (filter kotak pada integral image, ambang det(H) ≥ 1000 seperti
  jurnal).
- Kedua model ONNX dijalankan dengan `CPUExecutionProvider`; tidak ada
  ketergantungan pada CUDA.

## Batasan yang perlu diketahui

- **Detektor belajar dari anotasi Roboflow, bukan dermatolog.** Kualitas kotak
  mengikuti kualitas anotasi itu; tidak ada verifikasi klinis.
- Keputusan klasifikasi memakai MobileNetV2 + SVM (90,16%). Model SURF+HOG dari
  jurnal tetap ada dan dapat dipakai dengan `ML_WEIGHTS_FILENAME=svm_surf_hog.joblib`.
- Jumlah keypoint adalah statistik ekstraksi fitur, bukan jumlah jerawat.
- Data uji klasifier hanya 61 foto; lihat bagian Hasil untuk batas kepercayaannya.
- Aplikasi ini alat bantu penelitian, bukan diagnosis medis.
- `ml/weights/mobilenetv2-7.onnx` (14 MB) hanya dipakai oleh skrip pembanding
  `train_cnn.py`; aplikasi web tidak membutuhkannya.
