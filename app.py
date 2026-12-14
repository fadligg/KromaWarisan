"""KromaWarisan — Interactive Streamlit Web App for Historical Image Colorization.

Kelompok Gambarlabui | Final Project Deep Learning TA 2026/2027
"""

from __future__ import annotations

import base64
import csv
import io
import tempfile
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components
import torch
from PIL import Image, ImageOps

from src.infer import build_demo_model, colorize_pil_image
from src.models import load_generator_from_checkpoint

ROOT_DIR = Path(__file__).resolve().parent
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
SAMPLES_DIR = ROOT_DIR / "assets" / "samples"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

MODEL_SLOTS = {
    "Model 1 — Baseline U-Net (L1) ⭐ Rekomendasi": ("baseline_unet", CHECKPOINTS_DIR / "exp1_baseline_l1" / "model_best.pth"),
    "Model 1b — Baseline U-Net (L2)": ("baseline_unet", CHECKPOINTS_DIR / "exp1_baseline_l2" / "model_best.pth"),
    "Model 2 — ResNet34-UNet (+ Perceptual)": ("resnet34_unet", CHECKPOINTS_DIR / "exp2_resnet34_perceptual" / "model_best.pth"),
    "Model 3 — U-Net cGAN / Pix2Pix": ("unet_cgan", CHECKPOINTS_DIR / "exp3_unet_cgan" / "model_best.pth"),
}


def _pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_before_after_slider(before_img: Image.Image, after_img: Image.Image, height: int = 480) -> None:
    """Render a self-contained HTML5 interactive Before-After comparison slider."""
    b64_before = _pil_to_base64(before_img)
    b64_after = _pil_to_base64(after_img)

    html = f"""
    <div style="position:relative; width:100%; max-width:760px; margin:0 auto; overflow:hidden;
                border-radius:12px; box-shadow:0 6px 24px rgba(0,0,0,0.18); user-select:none;
                font-family:system-ui, sans-serif;">
      <img src="data:image/png;base64,{b64_after}"
           style="display:block; width:100%; height:auto; max-height:{height}px; object-fit:contain; background:#111;" />
      <div id="before-wrap"
           style="position:absolute; top:0; left:0; width:50%; height:100%; overflow:hidden;">
        <img src="data:image/png;base64,{b64_before}"
             style="display:block; width:100%; height:100%; max-height:{height}px; object-fit:contain; background:#111;" />
      </div>
      <div id="divider"
           style="position:absolute; top:0; left:50%; width:3px; height:100%; background:#ffffff;
                  box-shadow:0 0 6px rgba(0,0,0,0.6); pointer-events:none;">
        <div style="position:absolute; top:50%; left:-16px; width:34px; height:34px; margin-top:-17px;
                    border-radius:50%; background:#0f2447; color:#fff; border:2px solid #fff;
                    display:flex; align-items:center; justify-content:center; font-size:14px;">
          ⇄
        </div>
      </div>
      <span style="position:absolute; top:12px; left:12px; background:rgba(15,36,71,0.8); color:#fff;
                   padding:4px 10px; border-radius:6px; font-size:12px;">Before (Grayscale)</span>
      <span style="position:absolute; top:12px; right:12px; background:rgba(180,83,9,0.85); color:#fff;
                   padding:4px 10px; border-radius:6px; font-size:12px;">After (KromaWarisan)</span>
      <input id="ba-range" type="range" min="0" max="100" value="50"
             style="position:absolute; inset:0; width:100%; height:100%; opacity:0; cursor:ew-resize; margin:0;" />
    </div>
    <script>
      const rng = document.getElementById('ba-range');
      const wrap = document.getElementById('before-wrap');
      const div = document.getElementById('divider');
      const imgBefore = wrap.querySelector('img');
      function syncWidth() {{
        const w = wrap.parentElement.getBoundingClientRect().width;
        if (w > 0) {{
          imgBefore.style.width = w + 'px';
          imgBefore.style.maxWidth = 'none';
        }}
      }}
      syncWidth();
      window.addEventListener('resize', syncWidth);
      rng.addEventListener('input', (e) => {{
        const v = e.target.value + '%';
        wrap.style.width = v;
        div.style.left = v;
      }});
    </script>
    """
    components.html(html, height=height + 20)


@st.cache_resource(max_entries=1, show_spinner="Memuat model colorization...")
def _cached_load_checkpoint(ckpt_path_str: str) -> tuple[Any, dict[str, Any]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return load_generator_from_checkpoint(ckpt_path_str, device=device)


@st.cache_resource(max_entries=1, show_spinner="Menyiapkan model preview...")
def _cached_demo_model(variant: str) -> Any:
    return build_demo_model(variant=variant, base_channels=32)


def _discover_sample_images() -> dict[str, Path]:
    if not SAMPLES_DIR.exists():
        return {}
    return {
        p.stem.replace("_", " ").title(): p
        for p in sorted(SAMPLES_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }


def main() -> None:
    st.set_page_config(
        page_title="KromaWarisan — Historical Image Colorization",
        page_icon="🏛️",
        layout="wide",
    )

    st.title("🏛️ KromaWarisan — Historical Image Colorization")
    st.caption(
        "Prototipe pewarnaan arsip sejarah berbasis U-Net & CIE Lab | "
        "Kelompok Gambarlabui — Final Project Deep Learning TA 2026/2027"
    )

    with st.sidebar:
        st.header("⚙️ Konfigurasi Model")
        selected_label = st.selectbox("Pilih Varian Arsitektur", list(MODEL_SLOTS.keys()), index=0)
        default_variant, default_ckpt_path = MODEL_SLOTS[selected_label]

        uploaded_ckpt = st.file_uploader(
            "Atau unggah bobot `.pth` kustom",
            type=["pth", "pt"],
            help="Unggah file model_best.pth hasil training di Google Colab / Kaggle.",
        )

        st.divider()
        preserve_full_res = st.checkbox(
            "Pertahankan resolusi asli (Full-Res L)",
            value=True,
            help="Menggabungkan kanal L asli resolusi tinggi dengan prediksi warna ab yang di-upsample.",
        )
        view_mode = st.radio(
            "Mode Perbandingan",
            ["Interactive Slider", "Side-by-Side"],
            index=0,
        )

        st.divider()
        st.markdown("**Status Checkpoint Lokal:**")
        for label, (_, path) in MODEL_SLOTS.items():
            status_icon = "✅" if path.exists() else "⏳"
            st.text(f"{status_icon} {label.split('—')[0].strip()}")

    # Resolve model
    model = None
    is_trained = False
    model_info_text = selected_label

    if uploaded_ckpt is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pth") as tmp:
            tmp.write(uploaded_ckpt.read())
            tmp_path = tmp.name
        model, payload = _cached_load_checkpoint(tmp_path)
        is_trained = True
        variant = payload.get("config", {}).get("model", {}).get("variant", "custom")
        model_info_text = f"Custom Checkpoint ({variant})"
    elif default_ckpt_path.exists():
        model, payload = _cached_load_checkpoint(str(default_ckpt_path))
        is_trained = True
        epoch = payload.get("epoch", "?")
        model_info_text = f"{selected_label} (Epoch {epoch})"
    else:
        model = _cached_demo_model(default_variant)
        st.warning(
            f"Belum ada bobot terlatih pada `{default_ckpt_path.relative_to(ROOT_DIR)}`. "
            "Aplikasi berjalan dalam **Mode Preview MVP (untrained weights)** untuk memverifikasi alur end-to-end. "
            "Jalankan training di Colab lalu simpan `model_best.pth` atau unggah file `.pth` lewat sidebar."
        )

    # Input source selection
    col_in, col_out = st.columns([1, 2], gap="large")
    samples = _discover_sample_images()
    input_image: Image.Image | None = None
    input_name = "kroma_result"

    with col_in:
        st.subheader("1. Input Foto Sejarah")
        uploaded_img = st.file_uploader(
            "Unggah foto arsip (JPG / PNG / WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )

        if uploaded_img is not None:
            input_image = Image.open(uploaded_img)
            input_name = Path(uploaded_img.name).stem
        elif samples:
            sample_choice = st.selectbox("Atau pilih contoh arsip bawaan", list(samples.keys()))
            sample_path = samples[sample_choice]
            input_image = Image.open(sample_path)
            input_name = sample_path.stem
        else:
            st.info("Unggah gambar hitam-putih atau foto bersejarah untuk mulai mewarnai.")

        if input_image is not None:
            input_gray = ImageOps.exif_transpose(input_image).convert("L").convert("RGB")
            st.image(input_gray, caption=f"Preview Input ({input_gray.width}×{input_gray.height} px)", use_container_width=True)

    with col_out:
        st.subheader("2. Hasil Pewarnaan KromaWarisan")
        if input_image is not None and model is not None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            with st.spinner("Memproses kanal CIE Lab..."):
                colorized_img, infer_sec = colorize_pil_image(
                    model=model,
                    image=input_image,
                    device=device,
                    image_size=256,
                    preserve_original_resolution=preserve_full_res,
                )

            before_disp = ImageOps.exif_transpose(input_image).convert("L").convert("RGB")
            if not preserve_full_res:
                before_disp = before_disp.resize(colorized_img.size, Image.Resampling.BICUBIC)

            if view_mode == "Interactive Slider":
                render_before_after_slider(before_disp, colorized_img)
            else:
                c1, c2 = st.columns(2)
                c1.image(before_disp, caption="Before (Grayscale L)", use_container_width=True)
                c2.image(colorized_img, caption="After (KromaWarisan RGB)", use_container_width=True)

            m1, m2, m3 = st.columns(3)
            m1.metric("Model", model_info_text.split("(")[0].strip())
            m2.metric("Waktu Inferensi", f"{infer_sec:.3f} dtk")
            m3.metric("Status Bobot", "Terlatih (.pth)" if is_trained else "Preview (Untrained)")

            out_buf = io.BytesIO()
            colorized_img.save(out_buf, format="PNG")
            st.download_button(
                label="⬇️ Unduh Hasil Berwarna (PNG)",
                data=out_buf.getvalue(),
                file_name=f"{input_name}_kromawarisan.png",
                mime="image/png",
                type="primary",
            )
            st.caption(
                "Catatan: Warna yang dihasilkan merupakan estimasi berbasis Deep Learning (CIE Lab), "
                "bukan jaminan representasi warna historis absolut."
            )

    eval_csv = ROOT_DIR / "outputs" / "evaluation" / "comparison_metrics.csv"
    if eval_csv.exists():
        with st.expander("📊 Ringkasan Hasil Evaluasi 4 Model (433 Test Images Places365)"):
            with eval_csv.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if rows:
                display_cols = ["model", "psnr", "ssim", "mae_ab", "delta_e2000", "lpips", "fid"]
                table_data = [
                    {
                        col: (
                            f"{float(r[col]):.4f}" if col in {"ssim", "lpips"} and r.get(col)
                            else (f"{float(r[col]):.2f}" if col not in {"model"} and r.get(col) else r.get(col, ""))
                        )
                        for col in display_cols
                    }
                    for r in rows
                ]
                st.table(table_data)


if __name__ == "__main__":
    main()
