---
title: AcneVision — Deteksi Acne Vulgaris
emoji: 🧴
colorFrom: pink
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Klasifikasi jerawat dengan SURF + HOG + SVM
---

# AcneVision — Deteksi Acne Vulgaris

Aplikasi web berbasis Django untuk mengklasifikasikan citra kulit ke dalam tiga
kelas — **kulit normal**, **papula**, dan **pustula** — memakai pipeline
pengolahan citra klasik (bukan deep learning) dari penelitian *Analisis Kinerja
Ekstraksi Fitur SURF dan HOG pada Deteksi Acne Vulgaris* (Luthfi & Ali, 2026).

- **Fitur**: SURF (64) + HOG (1.764) + ringkasan warna ROI (10) = 1.838 dimensi.
- **Klasifier**: SVM, kernel terbaik `rbf`.
- **Hasil uji**: akurasi 80,33%, validasi silang 88,06% ± 0,87%, F1 86,89%.
- **Penanda area**: detektor bercak CIELAB + Laplacian-of-Gaussian, tanpa
  dependensi OpenCV/PyTorch/ONNX. Seluruh inferensi berjalan di CPU.

Halaman: **Beranda**, **Deteksi** (unggah berkas atau kamera langsung + crop),
**Riwayat**, **Penelitian** (grid hiperparameter, matriks konfusi, similarity),
dan **Tentang**.

Space ini adalah demo publik. Karena container gratis tidak punya volume
persisten, riwayat deteksi dan foto unggahan bersifat sementara: keduanya
kembali kosong setiap kali Space di-restart atau di-rebuild.

Kode sumber lengkap, dokumentasi arsitektur, dan skrip pelatihan ada di GitHub:
<https://github.com/iqbaal24/acne-vulgaris-surf-hog>

> Aplikasi ini alat bantu penelitian, bukan diagnosis medis. Selalu
> konsultasikan kondisi kulit ke dokter spesialis kulit.