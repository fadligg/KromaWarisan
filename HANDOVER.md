# Panduan Eksekusi Sekuensial & Serah-Terima Tim (HANDOVER)

Dokumen ini memastikan proyek **KromaWarisan** dijalankan **mengalir satu tahap demi satu tahap** dengan kriteria lolos (*Gate*) yang jelas, sehingga siapa pun anggota tim yang melanjutkan tinggal mengecek status dan meneruskan tanpa mengulang dari nol.

---

## 1. Perintah Wajib Sebelum Mulai / Melanjutkan

Setiap membuka sesi Google Colab atau mengambil alih folder proyek dari anggota sebelumnya, jalankan:

```bash
python -m src.status
```

Perintah ini otomatis memeriksa dataset, progress tiap eksperimen (`checkpoints/` & `outputs/`), file evaluasi, dan mencetak **satu rekomendasi langkah berikutnya** yang harus dijalankan.

---

## 2. Alur Sekuensial (Gate-by-Gate)

### Gate 0 — Verifikasi Inisiasi Kode
- **Perintah:** `pytest -v`
- **Kriteria Lolos:** Seluruh test (`test_config.py`, `test_color.py`, `test_models.py`, `test_pipeline_smoke.py`) berstatus `PASSED`.

### Gate 1 — Kurasi & Audit Dataset
- **Perintah:**
  1. `python -m src.data.prepare_places365 --download --raw-dir /content/places_raw`
  2. `python -m src.data.inspect_dataset`
- **Kriteria Lolos:**
  - `data/processed/manifest.csv` terbentuk dengan ±3.000–4.900 gambar (split `80% / 10% / 10%`).
  - `inspect_dataset` melaporkan `0` gambar corrupt dan menyimpan preview `outputs/data_preview.png`.
  - Folder `data/unpaired_heritage/` berisi minimal 20 foto sejarah hitam-putih *Public Domain*.

### Gate 2 — Training Sekuensial Model (Satu per Satu)
Jalankan berurutan agar kuota GPU Colab terkendali dan setiap model bisa dievaluasi sebelum lanjut:
1. **Exp-1 L1 (`configs/exp1_baseline_l1.yaml`)** -> cek `outputs/exp1_baseline_l1/training_curves.png` & sample visual.
2. **Exp-1 L2 (`configs/exp1_baseline_l2.yaml`)** -> bandingkan visual efek L2 (sepia/blur) vs L1.
3. **Exp-2 ResNet34-UNet (`configs/exp2_resnet34_perceptual.yaml`)** -> cek peningkatan ketajaman semantik & warna.
4. **Exp-3 U-Net cGAN (`configs/exp3_unet_cgan.yaml`)** -> cek stabilitas adversarial & tidak adanya *mode collapse*.

> **Jika sesi Colab putus di tengah epoch:** lanjutkan tanpa mengulang dari epoch 1 dengan menambahkan `--resume checkpoints/<exp>/model_last.pth`.

### Gate 3 — Evaluasi Komparatif Akhir
- **Perintah:**
  `python -m src.evaluate --checkpoints ...` (lihat Cell Tahap 4 di notebook)
- **Kriteria Lolos:**
  - Terbentuk `outputs/evaluation/comparison_metrics.csv` (PSNR, SSIM, MAE `ab`, ΔE, LPIPS, FID).
  - Terbentuk `outputs/evaluation/paired_test_comparison.png` & `unpaired_heritage_comparison.png`.

### Gate 4 — Integrasi & Demo Web (`app.py`)
- **Kriteria Lolos:**
  - Model terbaik (`model_best.pth`) terdeteksi otomatis di [app.py](app.py) (`✅` di sidebar).
  - Fitur upload foto, pilih varian model, interactive Before-After slider, dan download PNG berjalan normal di Streamlit.

---

## 3. Log Serah-Terima Sesi (Diisi Setiap Selesai Sesi Colab)

| Tanggal | PIC | Tahap Dikerjakan | Ringkasan Hasil / Metrik | Status & Catatan untuk Penerus |
|---|---|---|---|---|
| 2026-12-12 | Inisiasi Awal | Gate 0 (Setup Fundamental) | Struktur `src/`, configs, tests, notebook, & `app.py` siap | Siap dijalankan Gate 0 (`pytest -v`) & Gate 1 di Google Colab |
| *(isi berikutnya)* | ... | ... | ... | ... |
