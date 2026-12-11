# Dokumen &amp; gambar laporan

Direktori ini menampung bahan tulisan (skripsi/laporan) yang dihasilkan dari
eksperimen di repo ini: gambar statistik siap tempel, beserta keterangan gambar
(caption) yang menyebut angka persisnya.

Semua angka berasal dari artefak yang sama dengan yang dibaca aplikasi web
(`ml_training/results/*.json`), jadi gambar di sini dan halaman `/penelitian/`
tidak bisa saling bertentangan.

## Cara membuat ulang

Matplotlib **tidak** dipakai aplikasi web (grafik di halaman memakai SVG dari
JSON), jadi ia sengaja dipisah dari `requirements.txt` agar image deploy tetap
ramping:

```bash
pip install -r requirements-docs.txt
python ml_training/make_figures.py
```

Hasilnya ditulis ke `docs/figures/` dengan resolusi 150 dpi.

## Daftar gambar

| Berkas | Isi | Ukuran |
| --- | --- | --- |
| `fig01_akurasi_cellsize.png` | Akurasi uji terhadap ukuran sel HOG, dua panel (fitur jurnal vs fitur + warna), tiga kernel | 1402×604 |
| `fig02_profil_fitur.png` | Profil 10 fitur warna untuk satu citra per kelas, foto di sebelah kiri | 1792×1339 |
| `fig03_sebaran_latih_uji.png` | Sebaran akurasi latih vs uji seluruh 72 konfigurasi | 839×650 |
| `fig04_cv_folds.png` | Akurasi tiap fold cross-validation 5 fold + pita ±1 simpangan baku | 857×461 |

## Keterangan gambar

**Gambar 1 — `fig01_akurasi_cellsize.png`**

Kurva akurasi uji rata-rata terhadap ukuran sel HOG (4×4, 8×8, 16×16, 32×32)
untuk tiga kernel SVM, dipisah per set fitur. Tiap titik adalah rata-rata tiga
filter interpolasi (bicubic, bilinear, Lanczos3). Kedua panel memakai satu skala
sumbu-Y (40–90%) agar kemiringan garis dapat dibandingkan langsung. Titik
terbaik tiap panel ditandai cincin.

Temuan yang perlu ditulis: tanpa fitur warna, akurasi memuncak pada sel 4×4
(RBF 78,69%) lalu turun seiring sel diperbesar — tekstur halus yang membedakan
papula dan pustula hilang. Dengan tambahan 10 fitur warna, akurasi naik dan
justru memuncak pada sel yang lebih besar (RBF 8×8, 81,97%), karena informasi
warna tidak bergantung pada resolusi tekstur.

**Gambar 2 — `fig02_profil_fitur.png`**

Nilai 10 fitur warna (`ml/features.py::colour_vector`) untuk satu citra wakil
tiap kelas, dengan foto aslinya di kolom kiri. Latar berwarna mengelompokkan
fitur menurut yang diukurnya: kemerahan, inti purulen, kecerahan, saturasi, dan
luminansi. Kotak di kiri bawah mencantumkan jumlah keypoint SURF dan dimensi
vektor fitur (398). Sumbu-Y sama untuk ketiga baris agar profilnya bisa
dibandingkan.

Poin yang bisa dikutip: pada kelas pustula, `Core share` dan `Core/halo` bernilai
0,095 dan 0,336, sedangkan pada papula keduanya 0 dan pada kulit normal 0,01 dan
0,034 — inilah bukti bahwa ekstensi warna memang menangkap inti purulen, bukan
sekadar tingkat kemerahan. Perhatikan juga bahwa `Red mean` pustula (0,076)
justru lebih rendah daripada kulit normal (0,31), jadi kemerahan saja tidak cukup
untuk memisahkan kelas.

Citra wakil tiap baris dipilih otomatis: 25 berkas pertama kelas tersebut
diurutkan menurut kemerahan rata-rata, lalu diambil yang median, supaya gambarnya
tidak bergantung pada satu sampel kebetulan.

**Gambar 3 — `fig03_sebaran_latih_uji.png`**

Sebaran 72 konfigurasi pada bidang akurasi latih (X) versus akurasi uji (Y).
Warna menandakan kernel, bentuk menandakan set fitur (lingkaran = fitur jurnal,
kotak kosong = fitur + warna). Sebagian besar konfigurasi menempel di akurasi
latih ≈100% dengan akurasi uji jauh di bawahnya; jarak vertikal itu adalah
tingkat overfitting-nya. Tiga titik di kiri (akurasi latih ≈71%) adalah
konfigurasi 32×32 linear.

Catatan: sumbu X mengikuti rentang data (mulai ≈68%), bukan 0, supaya tiga titik
berakurasi latih rendah tetap terlihat tanpa menyeret seluruh grafik ke kiri.

**Gambar 4 — `fig04_cv_folds.png`**

Akurasi tiap fold cross-validation 5 fold untuk model terbaik
(bilinear · 16×16 · linear): 88,46 / 89,55 / 88,03 / 87,76 / 86,80, rata-rata
88,12% dengan simpangan baku 0,90. Garis putus-putus adalah rata-rata, pita hijau
adalah ±1 simpangan baku. Sebaran yang sempit (rentang 2,75 poin persen)
menunjukkan hasil tidak bergantung pada satu partisi data tertentu.

Catatan: sumbu-Y sengaja dipotong (87–89,5%) agar variasi antar fold terlihat;
jangan menuliskan angka ini sebagai perbandingan visual terhadap Gambar 1 atau 3
yang memakai skala penuh.

## Menambah gambar baru

Tambahkan satu fungsi `figure_*` di `ml_training/make_figures.py` dan panggil di
`main()`. Aturan yang dipakai di berkas itu, supaya semua gambar konsisten:

- Baca dari `ml_training/results/*.json`, jangan mengetik angka ke dalam kode.
- Satu skala per kelompok panel yang dibandingkan; jangan autoscale per panel.
- Label nilai ditempel di tiap titik, dengan offset berbeda per seri agar tidak
  bertumpuk saat garis menyatu.
- Tanpa `sharey` antar baris bila tiap baris punya sumbu-Y sendiri — `sharey`
  membuat label tick hilang di panel yang tick-nya dikosongkan.
- Sumbu atas dan kanan dimatikan (`spines[["top","right"]]`), grid di belakang
  data (`set_axisbelow(True)`).
