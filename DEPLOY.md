# Deploy gratis

Repo ini sudah berbentuk container: `Dockerfile`, `entrypoint.sh`
(migrate → collectstatic → gunicorn) dan endpoint `/healthz/`. Tidak butuh nginx
maupun CDN.

Isi image 42 MB (model 34 MB + video/aset statis). Puncak RAM ±195 MB, satu
prediksi 0,5–1,5 detik di CPU biasa (2,5 detik kalau dipaksa satu core).

## A. Render — rekomendasi (tanpa kartu kredit)

Tier gratis Render: **512 MB RAM, 0.1 CPU, 750 jam/bulan**, tidur setelah 15
menit tanpa traffic (bangun ±1 menit). `render.yaml` di root repo sudah
mengonfigurasi semuanya, jadi deploy-nya cuma import blueprint.

1. Pastikan commit terbaru sudah ada di GitHub (repo ini privat, itu tidak
   masalah).
2. Buka <https://dashboard.render.com/> → **Sign in with GitHub** → izinkan
   Render melihat repo `acne-vulgaris-surf-hog`.
3. **New +** → **Blueprint** → pilih repo → **Apply**.
4. Tunggu build pertama ±5–8 menit (pip install scipy/scikit-learn, unggah
   image 42 MB). Status berubah `Live` kalau health check `/healthz/` lulus.
5. URL-nya: `https://acne-vulgaris.onrender.com` (atau nama lain kalau diganti
   di `render.yaml`).

   **Ganti nama/subdomain:** cek dulu apakah namanya bebas — buka
   `https://<nama>.onrender.com`; kalau jawabannya `404` dengan header
   `x-render-routing: no-server`, nama itu masih kosong. Nama di onrender.com
   unik global, jadi banyak nama bagus sudah dipakai orang lain. Setelah dapat
   nama yang bebas, ubah **Settings → Name** di dashboard Render dulu (klik
   **Edit**, isi, lalu **Save**), baru ubah `name:` di `render.yaml` dan push.
   Kalau `render.yaml` diubah lebih dulu, blueprint menganggapnya service baru
   dan kamu dapat dua instance (dua-duanya memakan jatah 750 jam/bulan).

Blueprint otomatis mengisi `DJANGO_DEBUG=False`, `DJANGO_ALLOWED_HOSTS`,
`DJANGO_CSRF_TRUSTED_ORIGINS`, dan `DJANGO_SECRET_KEY` acak.

**Yang perlu diketahui soal 0.1 CPU:** pipeline SURF + HOG itu CPU-bound. Di
instance yang sudah jalan, satu prediksi (unggah → hasil) terukur **±15 detik**,
dan kunjungan pertama setelah service tidur menunggu ±1 menit. Cukup untuk demo
portofolio, tapi jangan dipakai menguji foto besar berulang-ulang.

## B. Kalau butuh cepat (perlu kartu untuk verifikasi)

Keduanya gratis, tapi bukan gratis-tanpa-kartu:

- **Google Cloud Run** — 1 vCPU penuh saat ada request, 180.000 vCPU-detik/bulan.
  Prediksi kembali 2–3 detik, cold start beberapa detik. `Dockerfile` yang sama
  jalan apa adanya; `entrypoint.sh` sudah membaca `$PORT` yang disuntik Cloud
  Run. Perlu akun GCP + kartu.
  ```sh
  gcloud run deploy acne-vision --source . --region=asia-southeast2 \
    --allow-unauthenticated --memory=1Gi --cpu=1 --timeout=120 \
    --set-env-vars=DJANGO_DEBUG=False,DJANGO_ALLOWED_HOSTS=.run.app,DJANGO_CSRF_TRUSTED_ORIGINS=https://*.run.app
  ```
- **Oracle Cloud Always Free** — VM ARM 4 core / 24 GB RAM, permanen, termasuk
  block volume (jadi riwayat deteksi tidak hilang). Jalankan image yang sama,
  taruh Caddy/nginx di depannya.

## C. Hugging Face Spaces (sekarang butuh PRO)

Hugging Face menolak Docker/Gradio Space di tier gratis dengan
`402 Payment Required`: sejak 2026 hosting Docker Space butuh langganan PRO.
Space **static** tetap gratis, tapi tidak bisa menjalankan Django.

Skrip `deploy/hf_space.py` tetap disimpan untuk kalau kamu punya PRO: skrip itu
membuat Space Docker, mengunggah 42 MB dalam satu commit (model besar lewat
Xet/LFS), dan menyetel env produksi + `DJANGO_SECRET_KEY` acak.

```sh
.venv/bin/hf auth login          # token role Write
.venv/bin/python deploy/hf_space.py
```

## Riwayat & foto bersifat sementara

Tidak ada volume persisten di tier gratis mana pun di atas, jadi `db.sqlite3`
dan `media/` kembali kosong setiap restart/redeploy. Riwayat deteksi akan hilang.
Untuk permanen, arahkan ke disk yang ter-mount:

```sh
DJANGO_DATABASE_PATH=/data/db.sqlite3
DJANGO_MEDIA_ROOT=/data/media
```

## Kalau gagal

| Gejala | Penyebab |
|---|---|
| Build gagal `pip install` | Lihat log **Events/Build** di Render |
| `400 Bad Request` / `DisallowedHost` | `DJANGO_ALLOWED_HOSTS` tidak memuat domain host |
| `403 CSRF verification failed` | `DJANGO_CSRF_TRUSTED_ORIGINS` harus `https://*.onrender.com` |
| Halaman 500 | Lihat **Logs**; `curl https://<domain>/healthz/` harus `{"status": "ok"}` |
| Prediksi selalu gagal | `ml/weights/svm_surf_hog.joblib` (34 MB) tidak ikut terbawa ke build |
| Kunjungan pertama lama | Service sedang bangun dari tidur (±1 menit) |