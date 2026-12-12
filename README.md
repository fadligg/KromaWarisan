# KromaWarisan — Historical Image Colorization

**Pengembangan Model Deep Learning Berbasis U-Net untuk Image Colorization pada Dokumentasi Sejarah dalam Mendukung Digital Heritage Preservation**

Kelompok **Gambarlabui** — Final Project Deep Learning TA 2026/2027:
- **Aldy Permana (1237050003)** — *Peran 1*: Studi literatur & pengumpulan dataset (`configs/places365_heritage_classes.txt`, `data/unpaired_heritage/`)
- **Andi Muhammad Mughni (1237050041)** — *Peran 2*: Preprocessing & persiapan data (`src/data/prepare_places365.py`, `src/data/dataset.py`, `src/utils/color.py`)
- **Daffa Najmudin Hanif (1237050114)** — *Peran 3*: Perancangan & implementasi U-Net (`src/models/`, `src/losses/`)
- **Fadli Haidar Nugraha (1237050077)** — *Peran 4*: Training, pengujian & evaluasi (`src/train.py`, `src/evaluate.py`, `src/metrics/`, `notebooks/KromaWarisan_Colab_Pipeline.ipynb`)
- **Fauzan Zianul Haq (1237050013)** — *Peran 5*: Integrasi sistem, visualisasi hasil, & dokumentasi laporan (`app.py`, `src/infer.py`, `outputs/evaluation/`, PPT & laporan final)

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

## Alur Eksekusi Utama di Google Colab (Direkomendasikan — Tanpa Beban Laptop Lokal)

Agar laptop lokal tetap ringan, seluruh download dataset, smoke test, training, dan evaluasi dijalankan di **Google Colab (GPU T4 16GB gratis)**:

1. **Upload folder `KromaWarisan/` ke Google Drive (`MyDrive/KromaWarisan`)** atau push ke GitHub lalu clone di Colab.
2. Buka `notebooks/KromaWarisan_Colab_Pipeline.ipynb` di Google Colab dengan runtime **T4 GPU**.
3. Jalankan cell secara berurutan:
   - **Verifikasi awal (`!pytest -v`)**: memastikan seluruh arsitektur model, konversi CIE Lab, dan training loop berjalan tanpa error sebelum training panjang.
   - **Kurasi Dataset Places365 (`val_256`)**: download arsip `val_256` ke disk sementara Colab (`/content/places_raw`) lalu menyalin subset terfilter (~4.000–4.900 gambar) ke `data/processed/` dengan split 80% Train / 10% Val / 10% Test (`manifest.csv`).
   - **Minggu 13 (Exp-1 & Exp-2)**: training `Baseline U-Net (L1)`, `Baseline U-Net (L2)`, dan `ResNet34-UNet (+ VGG16 Perceptual)`.
   - **Minggu 14 (Exp-3 & Evaluasi)**: training `U-Net cGAN (PatchGAN 70x70)` lalu jalankan `src.evaluate` untuk menghasilkan `outputs/evaluation/comparison_metrics.csv`, `paired_test_comparison.png`, dan `unpaired_heritage_comparison.png`.
   - Jika sesi Colab terputus di tengah epoch, lanjutkan dengan `--resume checkpoints/<exp>/model_last.pth`.

> **Tip Data Uji Nyata:** Tambahkan 20–50 foto sejarah hitam-putih Public Domain (Wikimedia Commons / Europeana / Arsip Nusantara) ke folder `data/unpaired_heritage/` sebelum menjalankan evaluasi Minggu 14.

---

## Deployment Demo Web MVP (Minggu 15–16)

1. Push repo `KromaWarisan/` (termasuk bobot `model_best.pth` atau unggah langsung lewat sidebar).
2. Deploy gratis ke **Streamlit Community Cloud** dengan file entrypoint `app.py` dan requirements `requirements-app.txt` (atau jalankan lokal dengan `streamlit run app.py` setelah model terlatih tersedia).

---

## Konvensi Ruang Warna CIE Lab (Single Source of Truth)

Semua modul memakai normalisasi yang konsisten (`src/utils/color.py`):
- `L` (`[0, 100]`) -> `L_norm = L / 50.0 - 1.0` dalam rentang `[-1, 1]`
- `ab` (`[-128, 127]`) -> `ab_norm = ab / 128.0` dalam rentang `[-1, 1]`
- Konversi diferensiabel `lab_tensors_to_rgb_torch` memastikan gradien dari **VGG16 Perceptual Loss** mengalir penuh ke generator.
