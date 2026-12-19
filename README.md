# KromaWarisan — Historical Image Colorization

<p align="center">
  <strong>Pengembangan Model Deep Learning Berbasis U-Net untuk Image Colorization pada Dokumentasi Sejarah dalam Mendukung Digital Heritage Preservation</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Deep%20Learning-Final%20Project-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Architecture-U--Net-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Framework-PyTorch-red?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Interface-Streamlit-FF4B4B?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Platform-Google%20Colab%20T4-yellow?style=for-the-badge" />
</p>

<p align="center">
  <em>Bringing Historical Memories Back to Life Through Deep Learning.</em>
</p>

<p align="center">
  <a href="https://kromawarisan-gambarlabui.streamlit.app/"><strong>🚀 Live Demo — Streamlit Community Cloud</strong></a>
</p>

---

## Daftar Isi

- [Tim Pengembang](#tim-pengembang)
- [Ringkasan Eksekutif Hasil Training](#ringkasan-eksekutif-hasil-training)
- [Dataset & Pengujian Awal](#dataset--pengujian-awal)
- [Analisis Proses & Grafik Training Tiap Model](#analisis-proses--grafik-training-tiap-model)
  - [1. Exp-1 Primary — Baseline U-Net (L1 Loss)](#1-exp-1-primary--baseline-u-net-l1-loss)
  - [2. Exp-1 Ablation — Baseline U-Net (L2 / MSE Loss)](#2-exp-1-ablation--baseline-u-net-l2--mse-loss)
  - [3. Exp-2 — Pretrained ResNet34-UNet (L1 + VGG16 Perceptual Loss)](#3-exp-2--pretrained-resnet34-unet-l1--vgg16-perceptual-loss)
  - [4. Exp-3 — U-Net cGAN / Pix2Pix (PatchGAN 70×70)](#4-exp-3--u-net-cgan--pix2pix-patchgan-70x70)
- [Evaluasi Komparatif Akhir (Test Set & Arsip Sejarah)](#evaluasi-komparatif-akhir-test-set--arsip-sejarah)
- [Struktur Proyek](#struktur-proyek)
- [Alur Eksekusi Utama di Google Colab](#alur-eksekusi-utama-di-google-colab)
- [Deployment Demo Web MVP](#deployment-demo-web-mvp)
- [Konvensi Ruang Warna CIE Lab](#konvensi-ruang-warna-cie-lab)

---

## Tim Pengembang

**Kelompok Gambarlabui** — Final Project Deep Learning TA 2026/2027

| No. | Nama | NIM | Tanggung Jawab |
|:---:|---|:---:|---|
| 1 | **Aldy Permana** | 1237050003 | Studi literatur & pengumpulan dataset |
| 2 | **Andi Muhammad Mugni Pabilla** | 1237050041 | Preprocessing & persiapan data |
| 3 | **Daffa Najmudin Hanif** | 1237050114 | Perancangan & implementasi U-Net |
| 4 | **Fadli Haidar Nugraha** | 1237050077 | Training, pengujian & evaluasi |
| 5 | **Fauzan Zianul Haq** | 1237050013 | Integrasi sistem, visualisasi hasil & dokumentasi laporan |

### Detail Pembagian Tugas

- **Peran 1 — Aldy Permana:** Studi literatur & pengumpulan dataset (`configs/places365_heritage_classes.txt`, `data/unpaired_heritage/`)
- **Peran 2 — Andi Muhammad Mughni:** Preprocessing & persiapan data (`src/data/prepare_places365.py`, `src/data/dataset.py`, `src/utils/color.py`)
- **Peran 3 — Daffa Najmudin Hanif:** Perancangan & implementasi U-Net (`src/models/`, `src/losses/`)
- **Peran 4 — Fadli Haidar Nugraha:** Training, pengujian & evaluasi (`src/train.py`, `src/evaluate.py`, `src/metrics/`, `notebooks/KromaWarisan_Colab_Pipeline.ipynb`)
- **Peran 5 — Fauzan Zianul Haq:** Integrasi sistem, visualisasi hasil & dokumentasi laporan (`app.py`, `src/infer.py`, `outputs/evaluation/`, PPT & laporan final)

---

## Ringkasan Eksekutif Hasil Training

Seluruh eksperimen dijalankan di **Google Colab (GPU NVIDIA Tesla T4 16GB, Python 3.13, AMP FP16)** melalui notebook [`notebooks/KromaWarisan_Colab_Pipeline.ipynb`](notebooks/KromaWarisan_Colab_Pipeline.ipynb). Sebelum training dimulai, seluruh unit & smoke test (`pytest -v`) lulus **13/13 (`PASSED`)**.

Setiap eksperimen ditargetkan berjalan selama **40 epoch** (`batch_size=16`, optimizer `Adam` dengan `lr=2e-4`, `beta1=0.5`, `beta2=0.999`, `grad_clip=1.0`, resolusi `256×256` pada ruang warna CIE Lab). Checkpoint terbaik (`model_best.pth`) dipilih secara konsisten berdasarkan **nilai `val_mae_ab` terendah**.

### Apa yang Terjadi Secara Keseluruhan?

1. **Konvergensi Stabil pada Model Regresi (Exp-1 & Exp-2):**
   Model berbasis regresi (`Baseline_L1` dan `ResNet34_Perceptual`) mengalami penurunan loss yang konsisten dan stabil menuju epoch 40. **Exp-2 (`ResNet34_Perceptual`)** mencapai performa terbaik di test set untuk fidelitas dan akurasi warna (**PSNR = 26.43 dB**, **SSIM = 0.9619**, **MAE_ab = 6.45**, **ΔE2000 = 7.61**), berkat transfer learning fitur semantik dari encoder ResNet34 ImageNet dan constraint struktural dari VGG16 Perceptual Loss.
2. **Efek Ablasi L2 vs L1 (`Baseline_L2` vs `Baseline_L1`):**
   Sesuai teori, `Baseline_L2` (MSE) menghasilkan warna yang cenderung lebih kalem/aman (rata-rata distribusi krominansi) dengan akurasi piksel dan FID yang lebih lemah (**FID = 34.51** vs **33.49** pada L1), meskipun LPIPS-nya sedikit lebih rendah (`0.1269` vs `0.1273`). `Baseline_L1` justru menghasilkan pewarnaan yang lebih bersih dan konsisten pada foto sejarah nyata (*unpaired*).
3. **Dinamika Adversarial pada `UNet_cGAN` (Exp-3):**
   Penambahan Discriminator `PatchGAN 70×70` menjaga `train_d_loss` stabil di sekitar **`0.61–0.65`** (tidak terjadi *mode collapse* total), tetapi memicu fluktuasi validasi yang cukup tajam antar-epoch (terdapat drop di epoch 14, 20, dan 28) serta mendorong warna lebih berani/kontras sehingga kadang muncul *color shift* kebiruan pada area netral. Akibatnya, metrik jarak warna piksel (`PSNR = 24.60 dB`, `MAE_ab = 7.70`, `ΔE2000 = 9.46`) berada di bawah model regresi, meski distribusi globalnya (`FID = 33.95`) tetap bersaing.

---

## Dataset & Pengujian Awal

- **Sumber Dataset:** Places365 (`val_256`), difilter berdasarkan 49 kategori arsitektur & situs bersejarah di `configs/places365_heritage_classes.txt`.
- **Hasil Kurasi:**
  - **46 kategori** berhasil dicocokkan (3 kategori tidak tersedia di metadata `val_256`: `abbey`, `cathedral/outdoor`, `town_house`).
  - **176 gambar** *near-grayscale* otomatis disaring keluar agar model hanya belajar dari referensi warna yang valid.
  - **Total Dataset Akhir:** **4.424 gambar** (`0` gambar corrupt), terbagi menjadi:
    - **Train:** `3.539` gambar (80%) — ditambah augmentasi *domain-gap* pada kanal `L` (*contrast jitter* `0.15`, *grain* `0.03`, *random crop* min `0.85`, *horizontal flip*).
    - **Validation:** `452` gambar (10%).
    - **Test:** `433` gambar (10%).
  - **Arsip Sejarah Nyata (*Unpaired*):** 2 foto hitam-putih historis di `data/unpaired_heritage/` (`arsip_gedung_kolonial_bw.png` dan `arsip_kastil_bw.jpg`).

<p align="center">
  <img src="outputs/data_preview.png" alt="Preview Dataset Places365 Heritage" width="90%" />
  <br/>
  <em>Contoh sampel gambar hasil kurasi dataset Places365 kategori heritage/arsitektur (<code>outputs/data_preview.png</code>).</em>
</p>

---

## Analisis Proses & Grafik Training Tiap Model

### 1. Exp-1 Primary — Baseline U-Net (L1 Loss)

- **Konfigurasi:** `configs/exp1_baseline_l1.yaml` | `BaselineUNet` 4-stage simetris (dilatih dari nol) | Loss: `L1(ab_pred, ab_gt)` | Durasi: 40 epoch penuh (~134,8 detik/epoch, total ±89,9 menit).
- **Checkpoint Terbaik:** **Epoch 39** (`val_MAE_ab = 6.62`, `val_PSNR = 26.02 dB`, `val_SSIM = 0.9591`, `val_ΔE76 = 10.56`, `val_loss = 0.0514`).

<p align="center">
  <img src="outputs/exp1_baseline_l1/training_curves.png" alt="Training Curves Exp-1 Baseline L1" width="92%" />
</p>

**Penjelasan Grafik (`outputs/exp1_baseline_l1/training_curves.png`):**
- **Loss per Epoch (kiri atas):** `Train G Loss` turun mulus dan konsisten dari `0.0631` (epoch 1) menjadi `0.0532` (epoch 40). `Val Loss` mengikuti pola penurunan yang sejajar dari `0.0579` menuju titik minimum `0.0514` pada epoch 39 (lalu `0.0520` di epoch 40). Fakta bahwa `Val Loss` terus menurun mengikuti `Train Loss` tanpa divergensi menunjukkan model belajar dengan generalisasi yang sehat dan **belum mengalami overfitting**.
- **Validation PSNR (kanan atas):** Kurva menunjukkan tren naik yang jelas dari `24.92 dB` (epoch 1) hingga mencapai puncak **`26.02 dB` pada epoch 39**. Osilasi kecil sebesar ±0.2–0.3 dB antar epoch (misalnya turun sesaat di epoch 12, 25, dan 36) merupakan fluktuasi wajar mini-batch validasi sebelum kembali menguat.
- **Validation SSIM (kiri bawah):** Konsisten naik dari `0.9519` (epoch 1) dan stabil di kisaran `0.957–0.959` pada paruh akhir training, memuncak di **`0.9591` pada epoch 39**. Nilai SSIM yang sangat tinggi menandakan struktur spasial gambar tetap terjaga baik karena kanal `L` ground-truth dipertahankan dan U-Net tidak merusak detail tepi.
- **Validation MAE kanal `ab` (kanan bawah):** Menunjukkan tren turun yang konsisten dari `7.44` (epoch 1) ke titik terendah **`6.62` pada epoch 39** (`6.69` di epoch 40), sejalan dengan pengurangan kesalahan prediksi krominansi secara bertahap.

---

### 2. Exp-1 Ablation — Baseline U-Net (L2 / MSE Loss)

- **Konfigurasi:** `configs/exp1_baseline_l2.yaml` | `BaselineUNet` 4-stage simetris | Loss: `MSE(ab_pred, ab_gt)` (L2).
- **Catatan Log Training:** Pada sesi Colab (`Cell 12`), training sempat dilanjutkan menggunakan `--resume checkpoints/exp1_baseline_l2/model_last.pth` tanpa file `history.json` dari epoch 1–34 di folder output, sehingga kurva yang terekam pada `history.csv` dan `training_curves.png` menampilkan **fase akhir training (Epoch 35–40)**. Rata-rata epoch terakhir ~146 detik/epoch (epoch 35 tercatat `293.6s` saat inisialisasi resume).
- **Checkpoint Terbaik (pada rentang tercatat):** **Epoch 35** (`val_MAE_ab = 6.78`, `val_PSNR = 25.77 dB`, `val_SSIM = 0.9581`, `val_ΔE76 = 10.81`, `val_loss = 0.0064`).

<p align="center">
  <img src="outputs/exp1_baseline_l2/training_curves.png" alt="Training Curves Exp-1 Baseline L2" width="92%" />
</p>

**Penjelasan Grafik (`outputs/exp1_baseline_l2/training_curves.png`):**
- **Loss per Epoch (kiri atas):** Skala loss jauh lebih kecil (`~0.0064–0.0068`) karena L2 mengkuadratkan error `ab_norm` yang berada di rentang `[-1, 1]`. Di epoch 35–40, `Train G Loss` turun sangat tipis dari `0.00672` ke `0.00663` (hampir mendatar/konvergen), sedangkan `Val Loss` berfluktuasi naik dari titik terbaik `0.00643` (epoch 35) ke `0.00678` (epoch 36) dan `0.00661` (epoch 40).
- **Validation PSNR (kanan atas):** Menunjukkan tren **menurun** dari `25.77 dB` (epoch 35) ke `25.56 dB` (epoch 40), dengan satu pemulihan kecil di epoch 37 (`25.73 dB`). Ini mengindikasikan model sudah melewati titik optimalnya sekitar epoch 35 dan mulai mengalami saturasi/overfit ringan.
- **Validation SSIM (kiri bawah):** Cenderung menurun dari `0.9581` (epoch 35) hingga `0.9556` (epoch 40), dengan lonjakan sesaat di epoch 39 (`0.9580`).
- **Validation MAE kanal `ab` (kanan bawah):** Berkebalikan dengan PSNR, error `MAE_ab` **meningkat** dari `6.78` (epoch 35) menjadi `6.98` (epoch 40). Secara keseluruhan, `Baseline_L2` kalah konsisten dibanding `Baseline_L1` (`6.78` vs `6.62`) karena fungsi kuadratik L2 lebih menoleransi error kecil di banyak piksel netral dan mendorong prediksi ke warna rata-rata (*sepia/desaturated*).

---

### 3. Exp-2 — Pretrained ResNet34-UNet (L1 + VGG16 Perceptual Loss)

- **Konfigurasi:** `configs/exp2_resnet34_perceptual.yaml` | Encoder `ResNet34` (pretrained ImageNet) + Decoder U-Net bilinear + *Full-Res L Refine* | Loss: `1.0 * L1 + 0.1 * VGG16_Perceptual` | Durasi: 40 epoch penuh (~150,4 detik/epoch, total ±100,3 menit).
- **Checkpoint Terbaik:** **Epoch 22** (`val_MAE_ab = 6.53`, `val_PSNR = 26.20 dB`, `val_SSIM = 0.9604`, `val_ΔE76 = 10.37`, `val_loss = 0.0763`).

<p align="center">
  <img src="outputs/exp2_resnet34_perceptual/training_curves.png" alt="Training Curves Exp-2 ResNet34 Perceptual" width="92%" />
</p>

**Penjelasan Grafik (`outputs/exp2_resnet34_perceptual/training_curves.png`):**
- **Loss per Epoch (kiri atas):** `Train G Loss` turun sangat tajam pada 2 epoch pertama (`0.0938` → `0.0825`) berkat bobot encoder ResNet34 yang sudah terlatih di ImageNet, lalu turun secara linear hingga `0.0617` di epoch 40. Namun pada kurva `Val Loss`, tampak **dua lonjakan (*spike*) tajam di fase awal**, yaitu pada **epoch 5 (`0.0902`)** dan **epoch 13 (`0.0900`)**, sebelum akhirnya jauh lebih stabil di kisaran `0.077–0.079` pada epoch 14–40. Mulai sekitar epoch 23 hingga 40, `Train G Loss` terus menurun sementara `Val Loss` mendatar di `~0.078`, menandakan munculnya *generalization gap* ringan—sehingga pemilihan `model_best.pth` di **epoch 22** berhasil mencegah overfitting.
- **Validation PSNR (kanan atas):** Dua *spike* loss pada epoch 5 dan 13 terlihat jelas sebagai penurunan tajam PSNR ke `24.87 dB` dan `24.37 dB` (kemungkinan akibat dinamika adaptasi BatchNorm/gradien dari VGG16 Perceptual Loss di awal fine-tuning). Setelah epoch 14, PSNR jauh lebih rapat di rentang `25.7–26.1 dB` dan mencapai puncaknya **`26.20 dB` pada epoch 22** (lalu `26.07 dB` di epoch 35).
- **Validation SSIM (kiri bawah):** Mengalami drop simetris pada epoch 5 (`0.9471`) dan epoch 13 (`0.9457`), lalu cepat pulih dan bertahan sangat tinggi di kisaran `0.958–0.9604` pada paruh kedua training (puncak `0.9604` di epoch 22 & 35).
- **Validation MAE kanal `ab` (kanan bawah):** Mengikuti pola terbalik dari PSNR—melonjak ke `7.98` (epoch 5) dan `7.90` (epoch 13), kemudian mereda stabil di bawah `6.9` pada epoch 20–40 dengan titik terbaik **`6.53` pada epoch 22**.

---

### 4. Exp-3 — U-Net cGAN / Pix2Pix (PatchGAN 70×70)

- **Konfigurasi:** `configs/exp3_unet_cgan.yaml` | Generator `BaselineUNet` + Discriminator `PatchGAN 70×70` | Loss Generator: `L_adv (BCE) + 100.0 * L1 + 0.05 * VGG16_Perceptual` | Durasi tercatat: **Epoch 5–40** via `--resume` (~286,0 detik/epoch, total ±171,6 menit untuk 36 epoch — hampir 2× lebih lama karena update bergantian `D` dan `G` serta perceptual loss).
- **Checkpoint Terbaik:** **Epoch 38** (`val_MAE_ab = 7.86`, `val_PSNR = 24.41 dB`, `val_SSIM = 0.9467`, `val_ΔE76 = 12.46`, `val_loss = 0.0612`).

<p align="center">
  <img src="outputs/exp3_unet_cgan/training_curves.png" alt="Training Curves Exp-3 UNet cGAN" width="92%" />
</p>

**Penjelasan Grafik (`outputs/exp3_unet_cgan/training_curves.png`):**
- **Loss per Epoch (kiri atas):** Terdapat tiga kurva karena sifat adversarial training:
  - `Train G Loss` (biru) berada pada skala `~8.05 → 7.75` karena bobot `lambda_l1 = 100.0` mendominasi skala numerik total loss Generator. Penurunannya sangat perlahan dan konstan.
  - `Train D Loss` (hijau putus-putus) bertahan sangat stabil di rentang **`0.6105 – 0.6517` (rata-rata `0.6341`)** sepanjang epoch 5–40. Dalam formulasi BCE GAN (`0.5 * (loss_real + loss_fake)`), nilai di sekitar `~0.63–0.69` (`ln(2) ≈ 0.693`) menunjukkan Discriminator dan Generator berada dalam keseimbangan kompetitif yang sehat—artinya **tidak terjadi *mode collapse* maupun kegagalan Discriminator**.
  - `Val Loss` (oranye, yang dihitung dari L1 validasi) berada di skala `~0.061–0.099`, tampak rata di grafik ini karena sumbu Y berbagi skala dengan `Train G Loss` (`0–8`).
- **Validation PSNR (kanan atas):** Berbeda dari Exp-1/Exp-2 yang stabil di `25–26 dB`, kurva PSNR pada cGAN berosilasi jauh lebih ekstrem di rentang **`21–24.4 dB`** dengan tiga penurunan tajam pada **epoch 14 (`20.79 dB`)**, **epoch 20 (`21.37 dB`)**, dan **epoch 28 (`18.92 dB`)**. Osilasi tajam ini khas pada pelatihan GAN ketika gradien adversarial mendorong Generator mengeksplorasi saturasi warna yang agresif sebelum kembali diseimbangkan oleh term `L1`. Puncak terbaik tercapai pada **epoch 38 (`24.41 dB`)**.
- **Validation SSIM (kiri bawah):** Mengikuti fluktuasi PSNR, berayun antara `0.880` hingga `0.947`, dengan lembah terdalam di epoch 20 (`0.8842`) dan epoch 28 (`0.8797`), lalu mencapai puncak **`0.9467` pada epoch 38**.
- **Validation MAE kanal `ab` (kanan bawah):** Berfluktuasi antara `7.86` hingga `12.46` (puncak error di epoch 28 sejalan dengan drop PSNR/SSIM), dan mencapai titik terbaik **`7.86` pada epoch 38**. Hal ini wajar karena adversarial loss tidak mengoptimalkan rata-rata piksel terdekat dengan ground truth, melainkan mencoba menghasilkan distribusi warna yang tampak realistis secara lokal di mata Discriminator.

---

## Evaluasi Komparatif Akhir (Test Set & Arsip Sejarah)

Evaluasi dilakukan menggunakan `python -m src.evaluate` pada **433 gambar Test Set Places365** (`outputs/evaluation/comparison_metrics.csv`) serta uji kualitatif pada **2 arsip foto sejarah hitam-putih asli** (`data/unpaired_heritage/`).

### Tabel Perbandingan Metrik Kuantitatif (433 Gambar Test Set)

| Model | Variant | Epoch Terbaik | PSNR (dB) ↑ | SSIM ↑ | MAE `ab` ↓ | ΔE76 ↓ | ΔE2000 ↓ | LPIPS ↓ | FID ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline_L2** | `baseline_unet` | 35 | 25.99 | 0.9596 | 6.69 | 10.70 | 8.15 | **0.1269** | 34.51 |
| **Baseline_L1** | `baseline_unet` | 39 | 26.22 | 0.9607 | 6.51 | 10.42 | 7.73 | 0.1273 | **33.49** |
| **ResNet34_Perceptual** | `resnet34_unet` | 22 | **26.43** | **0.9619** | **6.45** | **10.30** | **7.61** | 0.1315 | 33.75 |
| **UNet_cGAN** | `unet_cgan` | 38 | 24.60 | 0.9483 | 7.70 | 12.30 | 9.46 | 0.1438 | 33.95 |

<p align="center">
  <img src="outputs/evaluation/metrics_comparison_chart.png" alt="Grafik Perbandingan Metrik Evaluasi" width="95%" />
  <br/>
  <em>Ringkasan visual perbandingan seluruh metrik evaluasi pada 433 gambar Test Set (<code>outputs/evaluation/metrics_comparison_chart.png</code>).</em>
</p>

### Visualisasi Kualitatif: Paired Test Set (`Places365`)

<p align="center">
  <img src="outputs/evaluation/paired_test_comparison.png" alt="Perbandingan Visual Paired Test Set" width="95%" />
  <br/>
  <em>Perbandingan 6 sampel test set: Grayscale (L), Baseline_L2, Baseline_L1, ResNet34_Perceptual, UNet_cGAN, dan Ground Truth (<code>outputs/evaluation/paired_test_comparison.png</code>).</em>
</p>

**Temuan Utama pada Paired Test Set:**
- **ResNet34_Perceptual & Baseline_L1** menghasilkan keseimbangan warna paling dekat dengan referensi pada struktur bangunan, jalan, dan vegetasi (misal nuansa hijau tanaman di baris 1, 3, dan 6), sehingga meraih `PSNR`, `SSIM`, `MAE_ab`, dan `ΔE2000` terbaik.
- **Ambiguitas Multi-Modal Colorization:** Pada dinding bata merah (baris 1), keempat model cenderung memberi rona batu abu-abu/kecokelatan alih-alih merah bata cerah, karena dari kanal luminansi `L` saja material dinding bisa bernuansa netral maupun merah.
- **Trade-off Artifak:** Pada skenario lorong gelap (baris 4), `ResNet34_Perceptual` sesekali memunculkan bercak warna hijau/oranye lokal di area bayangan tengah, sedangkan `UNet_cGAN` memberi rona kebiruan yang lebih agresif pada aspal dan dinding (terlihat juga di baris 1, 3, 5, dan 6).

### Visualisasi Kualitatif: Foto Sejarah Asli (*Unpaired Heritage*)

<p align="center">
  <img src="outputs/evaluation/unpaired_heritage_comparison.png" alt="Perbandingan Visual Foto Sejarah Asli" width="95%" />
  <br/>
  <em>Inferensi pada 2 foto sejarah B&W nyata: Gedung Kolonial (atas) dan Kastil Bersejarah (bawah) (<code>outputs/evaluation/unpaired_heritage_comparison.png</code>).</em>
</p>

**Temuan Utama pada Foto Sejarah Nyata:**
- **Gedung Kolonial (baris atas):** `Baseline_L2`, `Baseline_L1`, dan `ResNet34_Perceptual` mampu memisahkan langit biru yang natural dan warna krem batu bangunan kolonial secara rapi. Sebaliknya, `UNet_cGAN` menghasilkan biru langit yang jauh lebih jenuh hingga warna biru ikut merembes (*color bleeding*) ke permukaan jalan aspal di bawah.
- **Kastil Bersejarah (baris bawah):** `Baseline_L1` tampil paling bersih dan realistis (hijau dedaunan di kiri dan warna batu abu-abu hangat yang konsisten). `Baseline_L2` tampak sedikit lebih kecokelatan/sepia. `ResNet34_Perceptual` cukup tajam namun menunjukkan bercak artefak hijau-oranye di bagian tengah dinding menara, sedangkan `UNet_cGAN` memberi kontras tinggi namun terdapat bercak warna biru/merah pada dinding batu depan.

### Kesimpulan Pemilihan Model

- **Model Terbaik untuk Akurasi & Fidelitas Kuantitatif:** **`ResNet34_Perceptual` (Exp-2)** unggul di 5 metrik utama (**PSNR `26.43 dB`**, **SSIM `0.9619`**, **MAE `ab` `6.45`**, **ΔE76 `10.30`**, **ΔE2000 `7.61`**).
- **Model Paling Konsisten untuk Visual Arsip Sejarah & FID:** **`Baseline_L1` (Exp-1)** meraih **FID terbaik (`33.49`)** dan menghasilkan warna paling bersih tanpa artefak bercak pada foto arsip nyata.
- Seluruh 4 checkpoint (`checkpoints/*/model_best.pth`) telah diekspor dan terintegrasi ke aplikasi **Streamlit (`app.py`)** sehingga pengguna dapat langsung membandingkan hasil keempat model secara interaktif.

---

## Struktur Proyek

```text
KromaWarisan/
├── app.py                              # Aplikasi web Streamlit Studio (Before-After slider + multi-model + download)
├── HANDOVER.md                         # Panduan eksekusi sekuensial (Gate-by-Gate) & log serah-terima tim
├── requirements.txt                    # Dependensi lengkap (training + evaluasi + UI)
├── requirements-app.txt                # Dependensi ringan untuk Streamlit Community Cloud
├── requirements-train.txt              # Dependensi khusus training di Google Colab
├── configs/
│   ├── default.yaml                    # Konfigurasi dasar (256x256 CIE Lab, Adam, split 80/10/10)
│   ├── places365_heritage_classes.txt  # 49 kategori arsitektur/warisan budaya Places365
│   ├── exp1_baseline_l1.yaml           # Model 1: Baseline U-Net (L1 Loss)
│   ├── exp1_baseline_l2.yaml           # Ablation: Baseline U-Net (L2 Loss)
│   ├── exp2_resnet34_perceptual.yaml   # Model 2: ResNet34-UNet (L1 + VGG16 Perceptual Loss)
│   └── exp3_unet_cgan.yaml             # Model 3: U-Net cGAN / Pix2Pix (PatchGAN 70x70 + L1)
├── checkpoints/                        # Bobot model_best.pth untuk keempat eksperimen
├── outputs/
│   ├── data_preview.png                # Preview dataset hasil kurasi Places365
│   ├── exp1_baseline_l1/               # history.csv & training_curves.png
│   ├── exp1_baseline_l2/               # history.csv & training_curves.png
│   ├── exp2_resnet34_perceptual/       # history.csv & training_curves.png
│   ├── exp3_unet_cgan/                 # history.csv & training_curves.png
│   └── evaluation/                     # comparison_metrics.csv/.json, grafik & grid perbandingan visual
├── src/
│   ├── utils/                          # seed.py, config.py, color.py (single source of truth CIE Lab)
│   ├── data/                           # prepare_places365.py, inspect_dataset.py, dataset.py
│   ├── models/                         # baseline_unet.py, resnet34_unet.py, patchgan.py, summary.py
│   ├── losses/                         # perceptual.py (VGG16 differentiable), gan_loss.py
│   ├── metrics/                        # evaluate_metrics.py (PSNR, SSIM, MAE_ab, DeltaE, LPIPS, FID)
│   ├── train.py                        # Training loop terpadu untuk semua skenario eksperimen
│   ├── evaluate.py                     # Evaluasi metrik kuantitatif & grid perbandingan visual
│   ├── select_best.py                  # Ranking kandidat model terbaik (fidelity + perceptual composite)
│   ├── export_weights.py               # Ekspor checkpoint ringan untuk inferensi
│   ├── status.py                       # Checker status sekuensial proyek
│   └── infer.py                        # Pipeline inferensi (CLI & Streamlit)
├── notebooks/
│   └── KromaWarisan_Colab_Pipeline.ipynb
├── assets/samples/                     # Contoh arsip hitam-putih bawaan untuk demo
└── tests/                              # Unit test & smoke test end-to-end (13 tests)
```

---

## Alur Eksekusi Utama di Google Colab

<p align="center">
  <img src="https://img.shields.io/badge/Recommended-Google%20Colab%20GPU-yellow?style=flat-square&logo=googlecolab" />
  <img src="https://img.shields.io/badge/GPU-T4%2016GB-green?style=flat-square" />
  <img src="https://img.shields.io/badge/Execution-Cloud%20Based-blue?style=flat-square" />
</p>

Seluruh download dataset, smoke test, training, dan evaluasi dijalankan di **Google Colab (GPU T4 16GB)**.

### Tahapan Eksekusi

1. **Persiapan Proyek & Verifikasi Awal (`!pytest -v`):**
   Buka `notebooks/KromaWarisan_Colab_Pipeline.ipynb` di Google Colab dengan runtime **T4 GPU**, hubungkan Google Drive/GitHub, lalu jalankan `!pytest -v` dan `python -m src.status`.
2. **Kurasi Dataset Places365 (`val_256`):**
   Download arsip `val_256` ke disk sementara Colab (`/content/places_raw`) dan susun `data/processed/manifest.csv` dengan split 80% Train / 10% Val / 10% Test.
3. **Training Sekuensial (Exp-1 L1, Exp-1 L2, Exp-2 ResNet34-UNet, Exp-3 U-Net cGAN):**
   Jika sesi Colab terputus di tengah epoch, lanjutkan dengan:
   ```bash
   python -m src.train --config configs/<exp>.yaml --resume checkpoints/<exp>/model_last.pth
   ```
4. **Evaluasi Komparatif (`python -m src.evaluate`):**
   Menghasilkan `outputs/evaluation/comparison_metrics.csv`, `paired_test_comparison.png`, dan `unpaired_heritage_comparison.png`.

---

## Deployment Demo Web MVP

- **Live Demo (Streamlit Community Cloud):** https://kromawarisan-gambarlabui.streamlit.app/

Aplikasi demo berbasis **Streamlit (`app.py`)** menyediakan pilihan varian model (`Baseline L1`, `Baseline L2`, `ResNet34-Perceptual`, `U-Net cGAN`), **Before-After Slider**, penyesuaian post-processing, serta tombol **Download** hasil pewarnaan.

1. Pastikan bobot `checkpoints/*/model_best.pth` tersedia (sudah disertakan di repo ini).
2. Entrypoint **Streamlit Community Cloud** menggunakan `app.py` dengan `requirements-app.txt`, atau jalankan lokal:
   ```bash
   pip install -r requirements-app.txt
   streamlit run app.py
   ```

---

## Konvensi Ruang Warna CIE Lab

**Single Source of Truth — `src/utils/color.py`**

Semua modul memakai normalisasi yang konsisten:

| Komponen | Rentang Awal | Normalisasi | Rentang Hasil |
|---|---|---|---|
| **L** | `[0, 100]` | `L_norm = L / 50.0 - 1.0` | `[-1, 1]` |
| **ab** | `[-128, 127]` | `ab_norm = ab / 128.0` | `[-1, 1]` |

Konversi diferensiabel `lab_tensors_to_rgb_torch` memastikan gradien dari **VGG16 Perceptual Loss** mengalir penuh ke generator dalam presisi FP32.

---

<p align="center">
  <strong>KromaWarisan — Historical Image Colorization</strong>
  <br/>
  <em>Preserving the Past, Reimagining History.</em>
  <br/><br/>
  Developed with dedication by <strong>Gambarlabui</strong>
  <br/>
  Final Project Deep Learning TA 2026/2027
</p>
