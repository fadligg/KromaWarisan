# KromaWarisan — Historical Image Colorization

<p align="center">
  <strong>Pengembangan Model Deep Learning Berbasis U-Net untuk Image Colorization pada Dokumentasi Sejarah dalam Mendukung Digital Heritage Preservation</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Deep%20Learning-Final%20Project-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Architecture-U--Net-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Framework-PyTorch-red?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Interface-Streamlit-FF4B4B?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-yellow?style=for-the-badge" />
</p>

<p align="center">
  <em>Bringing Historical Memories Back to Life Through Deep Learning.</em>
</p>

---

## Tim Pengembang

**Kelompok Gambarlabui** — Final Project Deep Learning TA 2026/2027

| No. | Nama | NIM | Tanggung Jawab |
|:---:|---|:---:|---|
| 1 | **Aldy Permana** | 1237050003 | Studi literatur & pengumpulan dataset |
| 2 | **Andi Muhammad Mughni** | 1237050041 | Preprocessing & persiapan data |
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

## Struktur Proyek

```text
KromaWarisan/
├── app.py                              # Aplikasi web Streamlit MVP (Before-After slider + download)
├── HANDOVER.md                         # Panduan eksekusi sekuensial (Gate-by-Gate) & log serah-terima tim
├── requirements.txt                    # Dependensi lengkap (training + evaluasi + UI)
├── requirements-app.txt                # Dependensi ringan untuk Streamlit Community Cloud
├── configs/
│   ├── default.yaml                    # Konfigurasi dasar (256x256 CIE Lab, Adam, split 80/10/10)
│   ├── places365_heritage_classes.txt  # 49 kategori arsitektur/warisan budaya Places365
│   ├── exp1_baseline_l1.yaml           # Model 1: Baseline U-Net (L1 Loss)
│   ├── exp1_baseline_l2.yaml           # Ablation: Baseline U-Net (L2 Loss)
│   ├── exp2_resnet34_perceptual.yaml   # Model 2: ResNet34-UNet (L1 + VGG16 Perceptual Loss)
│   └── exp3_unet_cgan.yaml            # Model 3: U-Net cGAN / Pix2Pix (PatchGAN 70x70 + L1)
├── src/
│   ├── utils/                          # seed.py, config.py, color.py (single source of truth CIE Lab)
│   ├── data/                           # prepare_places365.py, create_smoke_data.py, dataset.py
│   ├── models/                         # baseline_unet.py, resnet34_unet.py, patchgan.py
│   ├── losses/                         # perceptual.py (VGG16 differentiable), gan_loss.py
│   ├── metrics/                        # evaluate_metrics.py (PSNR, SSIM, MAE_ab, DeltaE, LPIPS, FID)
│   ├── train.py                        # Training loop terpadu untuk semua skenario eksperimen
│   ├── evaluate.py                     # Evaluasi metrik kuantitatif & grid perbandingan visual
│   └── infer.py                        # Pipeline inferensi (CLI & Streamlit)
├── notebooks/
│   └── KromaWarisan_Colab_Pipeline.ipynb
├── assets/samples/                     # Contoh arsip hitam-putih bawaan untuk demo
└── tests/                              # Unit test & smoke test end-to-end
```

---

## Alur Eksekusi Utama di Google Colab

<p align="center">
  <img src="https://img.shields.io/badge/Recommended-Google%20Colab%20GPU-yellow?style=flat-square&logo=googlecolab" />
  <img src="https://img.shields.io/badge/GPU-T4%2016GB-green?style=flat-square" />
  <img src="https://img.shields.io/badge/Execution-Cloud%20Based-blue?style=flat-square" />
</p>

Agar laptop lokal tetap ringan, seluruh download dataset, smoke test, training, dan evaluasi dijalankan di **Google Colab (GPU T4 16GB gratis)**.

### Tahapan Eksekusi

**1. Persiapan Proyek**

Upload folder `KromaWarisan/` ke Google Drive (`MyDrive/KromaWarisan`) atau push ke GitHub lalu clone di Colab.

**2. Membuka Notebook**

Buka `notebooks/KromaWarisan_Colab_Pipeline.ipynb` di Google Colab dengan runtime **T4 GPU**.

**3. Menjalankan Pipeline**

Jalankan cell secara berurutan:

- **Verifikasi Awal (`!pytest -v`)**

  Memastikan seluruh arsitektur model, konversi CIE Lab, dan training loop berjalan tanpa error sebelum training panjang.

- **Kurasi Dataset Places365 (`val_256`)**

  Download arsip `val_256` ke disk sementara Colab (`/content/places_raw`) lalu menyalin subset terfilter (~4.000–4.900 gambar) ke `data/processed/` dengan split 80% Train / 10% Val / 10% Test (`manifest.csv`).

- **Minggu 13 (Exp-1 & Exp-2)**

  Training `Baseline U-Net (L1)`, `Baseline U-Net (L2)`, dan `ResNet34-UNet (+ VGG16 Perceptual Loss)`.

- **Minggu 14 (Exp-3 & Evaluasi)**

  Training `U-Net cGAN (PatchGAN 70x70)` lalu jalankan `src.evaluate` untuk menghasilkan:
  - `outputs/evaluation/comparison_metrics.csv`
  - `outputs/evaluation/paired_test_comparison.png`
  - `outputs/evaluation/unpaired_heritage_comparison.png`

### Melanjutkan Training

Jika sesi Colab terputus di tengah epoch, lanjutkan dengan:

```bash
--resume checkpoints/<exp>/model_last.pth
```

> [!TIP]
> **Data Uji Nyata:** Tambahkan 20–50 foto sejarah hitam-putih Public Domain (Wikimedia Commons / Europeana / Arsip Nusantara) ke folder `data/unpaired_heritage/` sebelum menjalankan evaluasi Minggu 14.

---

## Deployment Demo Web MVP

**Minggu 15–16**

Aplikasi demo berbasis Streamlit menyediakan fitur **Before-After Slider** dan **Download** untuk menampilkan hasil proses pewarnaan gambar sejarah.

### Langkah Deployment

1. Push repo `KromaWarisan/` (termasuk bobot `model_best.pth` atau unggah langsung lewat sidebar).
2. Deploy gratis ke **Streamlit Community Cloud** dengan file entrypoint `app.py` dan requirements `requirements-app.txt` (atau jalankan lokal dengan `streamlit run app.py` setelah model terlatih tersedia).

---

## Konvensi Ruang Warna CIE Lab

**Single Source of Truth — `src/utils/color.py`**

Semua modul memakai normalisasi yang konsisten:

| Komponen | Rentang Awal | Normalisasi | Rentang Hasil |
|---|---|---|---|
| **L** | `[0, 100]` | `L_norm = L / 50.0 - 1.0` | `[-1, 1]` |
| **ab** | `[-128, 127]` | `ab_norm = ab / 128.0` | `[-1, 1]` |

Konversi diferensiabel `lab_tensors_to_rgb_torch` memastikan gradien dari **VGG16 Perceptual Loss** mengalir penuh ke generator.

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
