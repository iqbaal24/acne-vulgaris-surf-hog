# Deteksi Jerawat & Jenisnya — Tugas Akhir PCVK

Aplikasi web yang menerima foto wajah, mendeteksi area jerawat, dan
mengklasifikasikan jenisnya (blackhead, whitehead, papule, pustule, nodule).

Arsitektur: **Django (template + Bootstrap)** → **modul ML in-process** → **SQLite**.
Inferensi berjalan di dalam proses Django, tanpa service terpisah.

## Struktur

```
config/              settings, urls, wsgi
detector/            models, views, forms, urls, templates
ml/
  inference.py       load_model() + predict() -> Prediction
  labels.py          daftar kelas model
  weights/           best.pt (tidak di-commit)
ml_training/         notebook training (dijalankan di Kaggle/Colab)
scripts/             download_weights.sh
templates/           base.html
```

## Menjalankan

Butuh Python 3.12 (torch/ultralytics belum menyediakan wheel untuk versi lebih baru
di semua platform).

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python manage.py migrate
.venv/bin/python manage.py runserver
```

Buka http://127.0.0.1:8000/.

Jika `python3.12 -m venv` gagal dengan pesan `ensurepip is not available`,
paket `python3.12-venv` belum terpasang dan venv dibuat tanpa pip. Alternatif tanpa sudo:

```bash
python3.12 -m venv --without-pip .venv
curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
.venv/bin/python /tmp/get-pip.py
```

## Tes

```bash
.venv/bin/python manage.py test detector
```

Tujuh tes menutup alur unggah: halaman form, unggahan valid, halaman hasil,
riwayat, dan tiga kasus penolakan (ekstensi salah, file bukan gambar, ukuran
melebihi batas).

## Model

Weights tidak disimpan di repo. Unduh ke `ml/weights/best.pt`:

```bash
./scripts/download_weights.sh
```

Selama `ml/weights/best.pt` belum ada, `predict()` mengembalikan hasil kosong dan
seluruh alur web (upload, simpan, halaman hasil, riwayat) tetap bisa diuji.

Kontrak yang tidak boleh berubah:

```python
predict(image_path) -> Prediction(
    detections=[{"label": str, "confidence": float, "bbox": [x1, y1, x2, y2]}],
    annotated_image=BytesIO | None,
)
```

## Konfigurasi

Lihat `.env.example`. Semua nilai punya default yang aman untuk pengembangan.

## Catatan pengembangan

- `ml_training/` tidak di-import oleh aplikasi. Training dijalankan di Kaggle
  Notebook (GPU T4/P100) lalu hasilnya diunduh.
- Inferensi CPU cukup untuk demo: satu gambar selesai dalam hitungan ratusan
  milidetik sampai beberapa detik, tergantung ukuran model.
