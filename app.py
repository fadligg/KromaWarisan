"""KromaWarisan — Museum-Grade Interactive Streamlit Studio for Historical Image Colorization.

Kelompok Gambarlabui | Final Project Deep Learning TA 2026/2027
"""

from __future__ import annotations

import base64
import csv
import io
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

from src.infer import build_demo_model, colorize_pil_image
from src.models import (
    build_architecture_comparison_table,
    count_parameters,
    format_param_count,
    load_generator_from_checkpoint,
)
from src.utils.color import pil_to_lab_tensors

if sys.platform == "win32":
    torch.backends.mkldnn.enabled = False

ROOT_DIR = Path(__file__).resolve().parent
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
SAMPLES_DIR = ROOT_DIR / "assets" / "samples"
EVAL_DIR = ROOT_DIR / "outputs" / "evaluation"
DATA_PREVIEW_PATH = ROOT_DIR / "outputs" / "data_preview.png"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

MODEL_SLOTS: dict[str, tuple[str, Path, str]] = {
    "Model 1 — Baseline U-Net (L1)": (
        "baseline_unet",
        CHECKPOINTS_DIR / "exp1_baseline_l1" / "model_best.pth",
        "4-stage symmetric U-Net dengan L1 loss untuk ketajaman warna stabil.",
    ),
    "Model 1b — Baseline U-Net (L2)": (
        "baseline_unet",
        CHECKPOINTS_DIR / "exp1_baseline_l2" / "model_best.pth",
        "Varian ablasi L2 (MSE) untuk membandingkan efek desaturasi/sepia.",
    ),
    "Model 2 — ResNet34-UNet (+ Perceptual)": (
        "resnet34_unet",
        CHECKPOINTS_DIR / "exp2_resnet34_perceptual" / "model_best.pth",
        "Encoder pretrained ResNet34 + multi-scale VGG16 Perceptual Loss.",
    ),
    "Model 3 — U-Net cGAN / Pix2Pix": (
        "unet_cgan",
        CHECKPOINTS_DIR / "exp3_unet_cgan" / "model_best.pth",
        "Generator U-Net + PatchGAN 70×70 adversarial loss untuk warna lebih hidup.",
    ),
}

TEAM_MEMBERS = [
    ("Aldy Permana", "1237050003", "Studi Literatur & Pengumpulan Dataset", "Places365 heritage classes & arsip foto uji"),
    ("Andi Muhammad Mughni", "1237050041", "Preprocessing & Persiapan Data", "Kurasi dataset, CIE Lab pipeline & augmentasi"),
    ("Daffa Najmudin Hanif", "1237050114", "Perancangan & Implementasi U-Net", "Baseline U-Net, ResNet34-UNet, PatchGAN & Losses"),
    ("Fadli Haidar Nugraha", "1237050077", "Training, Pengujian & Evaluasi", "Training loop, metrik PSNR/SSIM/LPIPS/FID & Colab"),
    ("Fauzan Zianul Haq", "1237050013", "Integrasi Sistem & Visualisasi", "Streamlit app, inferensi, laporan & presentasi"),
]

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    padding-top: 1.6rem;
    padding-bottom: 3rem;
    max-width: 1280px;
}

/* Hero Banner */
.kw-hero {
    background: linear-gradient(135deg, #161C24 0%, #1C2330 55%, #231D16 100%);
    border: 1px solid rgba(212, 163, 89, 0.30);
    border-radius: 18px;
    padding: 1.7rem 2rem;
    margin-bottom: 1.4rem;
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.35);
    position: relative;
    overflow: hidden;
}
.kw-hero::after {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #9C6F34, #E5BC7A, #9C6F34);
}
.kw-eyebrow {
    font-size: 0.74rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #D4A359;
    font-weight: 700;
    margin-bottom: 0.35rem;
}
.kw-title {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 2.2rem;
    font-weight: 700;
    color: #F7F3EA;
    margin: 0;
    line-height: 1.15;
}
.kw-subtitle {
    color: #B6BFC9;
    font-size: 0.96rem;
    margin-top: 0.45rem;
    margin-bottom: 0.9rem;
    max-width: 780px;
}
.kw-pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
}
.kw-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.3rem 0.78rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.10);
    color: #E2E8F0;
}
.kw-pill-gold {
    background: rgba(212, 163, 89, 0.14);
    border-color: rgba(212, 163, 89, 0.42);
    color: #F3D19B;
}
.kw-pill-green {
    background: rgba(34, 197, 94, 0.12);
    border-color: rgba(34, 197, 94, 0.36);
    color: #86EFAC;
}

/* Section & Metric Cards */
.kw-card {
    background: #151B23;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    margin-bottom: 1rem;
}
.kw-card-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #F3EFE6;
    margin-bottom: 0.35rem;
    letter-spacing: 0.01em;
}
.kw-card-sub {
    font-size: 0.82rem;
    color: #9AA6B2;
    line-height: 1.5;
}
.kw-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin: 0.9rem 0 1.1rem 0;
}
@media (max-width: 900px) {
    .kw-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.kw-kpi {
    background: linear-gradient(180deg, #171D26 0%, #12171F 100%);
    border: 1px solid rgba(212, 163, 89, 0.18);
    border-radius: 12px;
    padding: 0.85rem 1rem;
}
.kw-kpi-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #8E9AA8;
    margin-bottom: 0.25rem;
}
.kw-kpi-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.05rem;
    font-weight: 600;
    color: #F7F3EA;
}

/* Pipeline Diagram */
.kw-flow {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
    padding: 1rem 1.2rem;
    background: #12171F;
    border: 1px solid rgba(212, 163, 89, 0.22);
    border-radius: 14px;
    margin: 0.6rem 0 1.2rem 0;
}
.kw-flow-node {
    background: #1B2330;
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 10px;
    padding: 0.55rem 0.9rem;
    font-size: 0.82rem;
    font-weight: 600;
    color: #F3EFE6;
}
.kw-flow-node span {
    display: block;
    font-size: 0.72rem;
    font-weight: 400;
    color: #D4A359;
    font-family: 'JetBrains Mono', monospace;
}
.kw-flow-arrow {
    color: #D4A359;
    font-weight: 700;
    font-size: 1.05rem;
}

/* Team cards */
.kw-team-card {
    background: #151B23;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-left: 3px solid #D4A359;
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    height: 100%;
}
.kw-team-name {
    font-weight: 700;
    font-size: 0.95rem;
    color: #F7F3EA;
}
.kw-team-nim {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: #D4A359;
    margin-bottom: 0.35rem;
}
.kw-team-role {
    font-size: 0.82rem;
    font-weight: 600;
    color: #CBD5E1;
}
.kw-team-desc {
    font-size: 0.78rem;
    color: #8E9AA8;
    margin-top: 0.2rem;
}

/* Sidebar polish */
section[data-testid="stSidebar"] {
    background-color: #11161D;
    border-right: 1px solid rgba(255, 255, 255, 0.07);
}
.kw-status-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.80rem;
    padding: 0.32rem 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.05);
}
.kw-badge-ok {
    color: #86EFAC;
    font-weight: 600;
    font-size: 0.74rem;
}
.kw-badge-wait {
    color: #94A3B8;
    font-size: 0.74rem;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.4rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.09);
}
.stTabs [data-baseweb="tab"] {
    padding: 0.65rem 1.15rem;
    font-weight: 600;
    border-radius: 10px 10px 0 0;
}
</style>
"""


def _pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_collage(before_img: Image.Image, after_img: Image.Image) -> Image.Image:
    """Create a labeled side-by-side PNG collage ready for reports & slides."""
    w, h = after_img.size
    before_resized = before_img.resize((w, h), Image.Resampling.BICUBIC).convert("RGB")
    after_rgb = after_img.convert("RGB")

    pad = 16
    header_h = 40
    canvas = Image.new("RGB", (w * 2 + pad * 3, h + header_h + pad * 2), (18, 22, 28))
    canvas.paste(before_resized, (pad, header_h + pad))
    canvas.paste(after_rgb, (w + pad * 2, header_h + pad))

    draw = ImageDraw.Draw(canvas)
    draw.text((pad + 6, 14), "BEFORE — Original Grayscale (L)", fill=(203, 213, 225))
    draw.text((w + pad * 2 + 6, 14), "AFTER — KromaWarisan Colorization (CIE Lab)", fill=(230, 184, 110))
    return canvas


def _build_lab_channel_previews(colorized_img: Image.Image) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Visualize L (luminance), a* (green-magenta), and b* (blue-yellow) channels."""
    preview_img = colorized_img.copy()
    preview_img.thumbnail((384, 384), Image.Resampling.BICUBIC)
    l_t, ab_t = pil_to_lab_tensors(preview_img)

    l_np = ((l_t.squeeze(0).numpy() + 1.0) * 0.5 * 255.0).clip(0, 255).astype(np.uint8)
    l_vis = Image.fromarray(l_np, mode="L").convert("RGB")

    a_norm = np.clip((ab_t[0].numpy() * 1.8 + 1.0) * 0.5, 0.0, 1.0)
    a_rgb = np.stack(
        [
            (a_norm * 255.0).astype(np.uint8),
            ((1.0 - a_norm) * 210.0).astype(np.uint8),
            np.full_like(l_np, 128),
        ],
        axis=-1,
    )

    b_norm = np.clip((ab_t[1].numpy() * 1.8 + 1.0) * 0.5, 0.0, 1.0)
    b_rgb = np.stack(
        [
            (b_norm * 245.0).astype(np.uint8),
            (b_norm * 215.0 + (1.0 - b_norm) * 70.0).astype(np.uint8),
            ((1.0 - b_norm) * 245.0).astype(np.uint8),
        ],
        axis=-1,
    )

    return l_vis, Image.fromarray(a_rgb, mode="RGB"), Image.fromarray(b_rgb, mode="RGB")


def render_before_after_slider(before_img: Image.Image, after_img: Image.Image, height: int = 500) -> None:
    """Render a smooth, responsive HTML5 interactive Before-After comparison lightbox."""
    b64_before = _pil_to_base64(before_img)
    b64_after = _pil_to_base64(after_img)

    html = f"""
    <div style="background:#0B0E13; border:1px solid rgba(212,163,89,0.28); border-radius:16px;
                padding:12px; box-shadow:0 16px 40px rgba(0,0,0,0.45); font-family:'Plus Jakarta Sans',system-ui,sans-serif;">
      <div id="ba-stage"
           style="position:relative; width:100%; max-width:820px; margin:0 auto; overflow:hidden;
                  border-radius:12px; user-select:none; background:#090B0F;">
        <img src="data:image/png;base64,{b64_after}"
             style="display:block; width:100%; height:auto; max-height:{height}px; object-fit:contain;" />
        <div id="before-wrap"
             style="position:absolute; top:0; left:0; width:50%; height:100%; overflow:hidden;">
          <img src="data:image/png;base64,{b64_before}"
               style="display:block; width:100%; height:100%; max-height:{height}px; object-fit:contain;" />
        </div>
        <div id="divider"
             style="position:absolute; top:0; left:50%; width:2px; height:100%;
                    background:linear-gradient(180deg, rgba(212,163,89,0.3), #E5BC7A, rgba(212,163,89,0.3));
                    box-shadow:0 0 12px rgba(0,0,0,0.85); pointer-events:none;">
          <div style="position:absolute; top:50%; left:-19px; width:38px; height:38px; margin-top:-19px;
                      border-radius:50%; background:rgba(15,20,28,0.92); color:#E5BC7A;
                      border:2px solid #E5BC7A; box-shadow:0 4px 16px rgba(0,0,0,0.6);
                      display:flex; align-items:center; justify-content:center; font-size:15px; font-weight:700;">
            ⇄
          </div>
        </div>
        <span style="position:absolute; top:12px; left:12px; background:rgba(14,17,22,0.78);
                     backdrop-filter:blur(6px); border:1px solid rgba(255,255,255,0.16); color:#E2E8F0;
                     padding:4px 10px; border-radius:999px; font-size:11px; font-weight:600; letter-spacing:0.04em;">
          BEFORE · GRAYSCALE
        </span>
        <span style="position:absolute; top:12px; right:12px; background:rgba(156,111,52,0.84);
                     backdrop-filter:blur(6px); border:1px solid rgba(229,188,122,0.45); color:#FFF8EB;
                     padding:4px 10px; border-radius:999px; font-size:11px; font-weight:600; letter-spacing:0.04em;">
          AFTER · KROMAWARISAN
        </span>
        <span id="ba-pct"
              style="position:absolute; bottom:12px; left:50%; transform:translateX(-50%);
                     background:rgba(14,17,22,0.78); border:1px solid rgba(212,163,89,0.35);
                     color:#F3D19B; padding:3px 10px; border-radius:999px; font-size:11px; font-weight:600;">
          After 50%
        </span>
        <input id="ba-range" type="range" min="0" max="100" value="50" aria-label="Before after comparison slider"
               style="position:absolute; inset:0; width:100%; height:100%; opacity:0; cursor:ew-resize; margin:0;" />
      </div>
    </div>
    <script>
      const rng = document.getElementById('ba-range');
      const wrap = document.getElementById('before-wrap');
      const div = document.getElementById('divider');
      const pct = document.getElementById('ba-pct');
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
      new ResizeObserver(syncWidth).observe(wrap.parentElement);
      rng.addEventListener('input', (e) => {{
        const val = Number(e.target.value);
        const afterPct = 100 - val;
        wrap.style.width = val + '%';
        div.style.left = val + '%';
        pct.textContent = `After ${{afterPct}}%`;
      }});
    </script>
    """
    if hasattr(st, "iframe"):
        st.iframe(html, height=height + 44)
    else:
        components.html(html, height=height + 44)


@st.cache_resource(max_entries=1, show_spinner="Memuat bobot model colorization...")
def _cached_load_checkpoint(ckpt_path_str: str) -> tuple[Any, dict[str, Any]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return load_generator_from_checkpoint(ckpt_path_str, device=device)


@st.cache_resource(max_entries=1, show_spinner="Menyiapkan model preview...")
def _cached_demo_model(variant: str) -> Any:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return build_demo_model(variant=variant, base_channels=32).to(device)


@st.cache_data(show_spinner=False)
def _cached_arch_table() -> list[dict[str, Any]]:
    return build_architecture_comparison_table(base_channels=64)


def _discover_sample_images() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for folder in (SAMPLES_DIR, ROOT_DIR / "data" / "unpaired_heritage"):
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                label = p.stem.replace("_", " ").title()
                if label not in found:
                    found[label] = p
    return found


def _build_available_slots() -> dict[str, tuple[str, Path, str]]:
    slots = dict(MODEL_SLOTS)
    dryrun_ckpt = CHECKPOINTS_DIR / "dryrun" / "model_best.pth"
    if dryrun_ckpt.exists():
        slots["Local Dry-Run — Baseline U-Net (1 Epoch)"] = (
            "baseline_unet",
            dryrun_ckpt,
            "Checkpoint lokal hasil dry-run 1 epoch di GPU untuk pengujian cepat end-to-end.",
        )
    return slots


def _render_hero(device_label: str, is_trained: bool, active_model_short: str) -> None:
    weight_pill_cls = "kw-pill kw-pill-green" if is_trained else "kw-pill kw-pill-gold"
    weight_pill_txt = "● Model Terlatih (.pth)" if is_trained else "● Mode Preview MVP"
    st.markdown(
        f"""
        <div class="kw-hero">
          <div class="kw-eyebrow">Digital Heritage Preservation · Kelompok Gambarlabui</div>
          <h1 class="kw-title">🏛️ KromaWarisan Studio</h1>
          <p class="kw-subtitle">
            Restorasi warna arsip sejarah hitam-putih berbasis <strong>U-Net</strong> &amp; ruang warna
            <strong>CIE Lab</strong> — mempertahankan detail luminansi asli sambil merekonstruksi krominansi historis.
          </p>
          <div class="kw-pill-row">
            <span class="kw-pill kw-pill-gold">⚡ Compute: {device_label}</span>
            <span class="{weight_pill_cls}">{weight_pill_txt}</span>
            <span class="kw-pill">🧠 Aktif: {active_model_short}</span>
            <span class="kw-pill">📐 Ruang Warna: CIE Lab (L → ab)</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_architecture_tab() -> None:
    st.subheader("Perancangan & Perbandingan Arsitektur U-Net")
    st.caption(
        "Ringkasan arsitektur generator & diskriminator yang diimplementasikan di `src/models/` dan `src/losses/`."
    )

    st.markdown(
        """
        <div class="kw-flow">
          <div class="kw-flow-node">Foto Arsip B&amp;W<span>Grayscale / RGB</span></div>
          <div class="kw-flow-arrow">→</div>
          <div class="kw-flow-node">Ekstraksi CIE Lab<span>L ∈ [-1, 1]</span></div>
          <div class="kw-flow-arrow">→</div>
          <div class="kw-flow-node">Generator U-Net<span>Encoder + Skip + Decoder</span></div>
          <div class="kw-flow-arrow">→</div>
          <div class="kw-flow-node">Prediksi Krominansi<span>ab ∈ [-1, 1] (Tanh)</span></div>
          <div class="kw-flow-arrow">→</div>
          <div class="kw-flow-node">Full-Res Merge<span>L asli + ab upsample → RGB</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    rows = _cached_arch_table()
    cols = st.columns(len(rows), gap="medium")
    for col, row in zip(cols, rows):
        with col:
            st.markdown(
                f"""
                <div class="kw-card">
                  <div class="kw-card-title">{row['name']}</div>
                  <div class="kw-kpi-val" style="color:#E5BC7A; margin:0.3rem 0;">
                    {row['params_pretty']} params · {row['size_mb']:.1f} MB
                  </div>
                  <div class="kw-card-sub">
                    <strong>Arsitektur:</strong> {row['architecture']}<br/>
                    <strong>Fungsi Loss:</strong> {row['objective']}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Spesifikasi Tabel Parameter (FP32)")
    display_rows = [
        {
            "Model": r["name"],
            "Class": r["class_name"],
            "Total Parameters": f"{r['total_params']:,} ({r['params_pretty']})",
            "FP32 Size (MB)": f"{r['size_mb']:.2f}",
            "Objective": r["objective"],
        }
        for r in rows
    ]
    st.dataframe(display_rows, width="stretch", hide_index=True)

    st.markdown("#### Desain Fungsi Loss (`src/losses/`)")
    l1_col, perc_col, gan_col = st.columns(3, gap="medium")
    with l1_col:
        st.markdown(
            """
            <div class="kw-card">
              <div class="kw-card-title">1. L1 vs L2 Regression Loss</div>
              <div class="kw-card-sub">
                L1 (MAE) pada kanal <code>ab</code> menghasilkan warna yang lebih tegas dan mengurangi
                efek rata-rata kecokelatan (<em>sepia/desaturated</em>) dibandingkan L2 (MSE).
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with perc_col:
        st.markdown(
            """
            <div class="kw-card">
              <div class="kw-card-title">2. VGG16 Perceptual Loss</div>
              <div class="kw-card-sub">
                Konversi diferensiabel <code>Lab → sRGB</code> diikuti ekstraksi fitur multi-skala
                VGG16 (<code>relu1_2</code> s.d. <code>relu4_3</code>) dalam FP32 agar stabil di AMP.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with gan_col:
        st.markdown(
            """
            <div class="kw-card">
              <div class="kw-card-title">3. PatchGAN 70×70 Adversarial</div>
              <div class="kw-card-sub">
                Diskriminator kondisional menilai kewajaran patch lokal <code>(L, ab)</code> dengan
                dukungan BCE/LSGAN + <em>one-sided label smoothing</em> dikombinasikan dengan <code>λ·L1</code>.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_evaluation_and_team_tab() -> None:
    st.subheader("Hasil Evaluasi Komparatif & Profil Tim")

    metrics_csv = EVAL_DIR / "comparison_metrics.csv"
    if metrics_csv.exists():
        with metrics_csv.open("r", encoding="utf-8") as f:
            metric_rows = list(csv.DictReader(f))
        if metric_rows:
            st.markdown("#### Tabel Metrik Kuantitatif Test Set")
            st.dataframe(metric_rows, width="stretch", hide_index=True)
    else:
        st.info(
            "Belum ada file `outputs/evaluation/comparison_metrics.csv`. "
            "Setelah seluruh model selesai dilatih & dievaluasi di Google Colab, letakkan folder `outputs/evaluation/` "
            "di sini untuk menampilkan tabel metrik PSNR, SSIM, MAE ab, ΔE, LPIPS, dan FID secara otomatis."
        )

    img_col1, img_col2 = st.columns(2, gap="medium")
    paired_png = EVAL_DIR / "paired_test_comparison.png"
    unpaired_png = EVAL_DIR / "unpaired_heritage_comparison.png"

    with img_col1:
        if paired_png.exists():
            st.image(str(paired_png), caption="Perbandingan Paired Test Set", width="stretch")
        elif DATA_PREVIEW_PATH.exists():
            st.image(
                str(DATA_PREVIEW_PATH),
                caption="Preview Kurasi Dataset Places365 (46 Kategori Warisan Budaya)",
                width="stretch",
            )
    with img_col2:
        if unpaired_png.exists():
            st.image(str(unpaired_png), caption="Perbandingan Arsip Sejarah Nyata (Unpaired)", width="stretch")

    st.divider()
    st.markdown("#### 👥 Tim Pengembang — Kelompok Gambarlabui")
    st.caption("Final Project Deep Learning TA 2026/2027")

    row1 = st.columns(3, gap="medium")
    for col, (name, nim, role, desc) in zip(row1, TEAM_MEMBERS[:3]):
        with col:
            st.markdown(
                f"""
                <div class="kw-team-card">
                  <div class="kw-team-name">{name}</div>
                  <div class="kw-team-nim">NIM {nim}</div>
                  <div class="kw-team-role">{role}</div>
                  <div class="kw-team-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    row2 = st.columns(2, gap="medium")
    for col, (name, nim, role, desc) in zip(row2, TEAM_MEMBERS[3:]):
        with col:
            st.markdown(
                f"""
                <div class="kw-team-card">
                  <div class="kw-team-name">{name}</div>
                  <div class="kw-team-nim">NIM {nim}</div>
                  <div class="kw-team-role">{role}</div>
                  <div class="kw-team-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    st.set_page_config(
        page_title="KromaWarisan — Historical Image Colorization Studio",
        page_icon="🏛️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_label = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    available_slots = _build_available_slots()
    slot_labels = list(available_slots.keys())
    default_idx = next(
        (i for i, lbl in enumerate(slot_labels) if available_slots[lbl][1].exists()),
        2 if len(slot_labels) > 2 else 0,
    )

    with st.sidebar:
        st.markdown("### ⚙️ Studio Controls")
        selected_label = st.selectbox("Pilih Varian Arsitektur", slot_labels, index=default_idx)
        default_variant, default_ckpt_path, slot_desc = available_slots[selected_label]
        st.caption(slot_desc)

        uploaded_ckpt = st.file_uploader(
            "Unggah Bobot Kustom (`.pth` / `.pt`)",
            type=["pth", "pt"],
            help="Unggah file model_best.pth hasil training di Google Colab / lokal.",
        )

        st.divider()
        st.markdown("### 🎛️ Pengaturan Output")
        view_mode = st.radio(
            "Mode Perbandingan",
            ["Interactive Slider", "Side-by-Side", "Inspeksi Kanal CIE Lab"],
            index=0,
        )
        preserve_full_res = st.toggle(
            "Pertahankan Resolusi Asli (Full-Res L)",
            value=True,
            help="Menggabungkan kanal L asli resolusi tinggi dengan prediksi ab yang di-upsample.",
        )
        vibrancy = st.slider(
            "Intensitas Warna (Vibrancy)",
            min_value=0.6,
            max_value=1.6,
            value=1.0,
            step=0.05,
            help="Penyesuaian saturasi halus pasca-inferensi tanpa mengubah struktur luminansi.",
        )

        st.divider()
        st.markdown("### 📦 Status Checkpoint Lokal")
        status_html = []
        for label, (_, path, _) in available_slots.items():
            short = label.split("—")[0].strip()
            if path.exists():
                badge = '<span class="kw-badge-ok">● Siap (.pth)</span>'
            else:
                badge = '<span class="kw-badge-wait">○ Belum ada</span>'
            status_html.append(f'<div class="kw-status-row"><span>{short}</span>{badge}</div>')
        st.markdown("".join(status_html), unsafe_allow_html=True)

    # Resolve active generator model
    is_trained = False
    model_info_text = selected_label
    if uploaded_ckpt is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pth") as tmp:
            tmp.write(uploaded_ckpt.read())
            tmp_path = tmp.name
        model, payload = _cached_load_checkpoint(tmp_path)
        is_trained = True
        variant = payload.get("config", {}).get("model", {}).get("variant", "custom")
        epoch = payload.get("epoch", "?")
        model_info_text = f"Custom ({variant}, Epoch {epoch})"
    elif default_ckpt_path.exists():
        model, payload = _cached_load_checkpoint(str(default_ckpt_path))
        is_trained = True
        epoch = payload.get("epoch", "?")
        model_info_text = f"{selected_label.split('—')[0].strip()} (Epoch {epoch})"
    else:
        model = _cached_demo_model(default_variant)
        model_info_text = f"{selected_label.split('—')[0].strip()} (Preview)"

    param_pretty = format_param_count(count_parameters(model)["total"])
    _render_hero(device_label=device_label, is_trained=is_trained, active_model_short=model_info_text)

    if not is_trained:
        st.info(
            f"Bobot terlatih belum ditemukan di `{default_ckpt_path.relative_to(ROOT_DIR)}`. "
            "Aplikasi aktif dalam **Mode Preview MVP** — unggah file `.pth` dari hasil training Colab di sidebar "
            "atau pilih slot `Local Dry-Run` jika tersedia."
        )

    tab_studio, tab_arch, tab_eval = st.tabs(
        ["🎨 Studio Pewarnaan", "🧠 Arsitektur U-Net", "📊 Evaluasi & Tim"]
    )

    with tab_studio:
        col_in, col_out = st.columns([1, 2.05], gap="large")
        samples = _discover_sample_images()
        input_image: Image.Image | None = None
        input_name = "kroma_result"

        with col_in:
            st.markdown("#### 1. Sumber Foto Sejarah")
            uploaded_img = st.file_uploader(
                "Seret atau pilih foto arsip (JPG / PNG / WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
            )

            if uploaded_img is not None:
                input_image = Image.open(uploaded_img)
                input_name = Path(uploaded_img.name).stem
            elif samples:
                sample_choice = st.selectbox("Atau gunakan arsip bawaan", list(samples.keys()))
                sample_path = samples[sample_choice]
                input_image = Image.open(sample_path)
                input_name = sample_path.stem
            else:
                st.warning("Unggah gambar hitam-putih atau foto bersejarah untuk mulai mewarnai.")

            if input_image is not None:
                input_gray = ImageOps.exif_transpose(input_image).convert("L").convert("RGB")
                st.image(
                    input_gray,
                    caption=f"Input Grayscale · {input_gray.width}×{input_gray.height} px",
                    width="stretch",
                )
                st.markdown(
                    f"""
                    <div class="kw-card" style="padding:0.75rem 0.95rem;">
                      <div class="kw-card-sub">
                        <strong>Berkas:</strong> <code>{input_name}</code><br/>
                        <strong>Dimensi Asli:</strong> {input_gray.width} × {input_gray.height} px<br/>
                        <strong>Mode Output:</strong> {'Full-Resolution L' if preserve_full_res else '256 × 256 px'}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with col_out:
            st.markdown("#### 2. Hasil Restorasi Warna")
            if input_image is not None:
                with st.spinner("Memproses prediksi krominansi CIE Lab..."):
                    colorized_img, infer_sec = colorize_pil_image(
                        model=model,
                        image=input_image,
                        device=device,
                        image_size=256,
                        preserve_original_resolution=preserve_full_res,
                    )

                if abs(vibrancy - 1.0) > 1e-3:
                    colorized_img = ImageEnhance.Color(colorized_img).enhance(vibrancy)

                before_disp = ImageOps.exif_transpose(input_image).convert("L").convert("RGB")
                if not preserve_full_res:
                    before_disp = before_disp.resize(colorized_img.size, Image.Resampling.BICUBIC)

                if view_mode == "Interactive Slider":
                    render_before_after_slider(before_disp, colorized_img)
                elif view_mode == "Side-by-Side":
                    c1, c2 = st.columns(2, gap="medium")
                    c1.image(before_disp, caption="Before · Grayscale (L)", width="stretch")
                    c2.image(colorized_img, caption="After · KromaWarisan (RGB)", width="stretch")
                else:
                    c1, c2 = st.columns(2, gap="medium")
                    c1.image(before_disp, caption="Before · Grayscale (L)", width="stretch")
                    c2.image(colorized_img, caption="After · KromaWarisan (RGB)", width="stretch")
                    l_vis, a_vis, b_vis = _build_lab_channel_previews(colorized_img)
                    ch1, ch2, ch3 = st.columns(3, gap="small")
                    ch1.image(l_vis, caption="Kanal L* (Luminansi)", width="stretch")
                    ch2.image(a_vis, caption="Kanal a* (Hijau ↔ Merah)", width="stretch")
                    ch3.image(b_vis, caption="Kanal b* (Biru ↔ Kuning)", width="stretch")

                st.markdown(
                    f"""
                    <div class="kw-kpi-grid">
                      <div class="kw-kpi">
                        <div class="kw-kpi-label">Model Aktif</div>
                        <div class="kw-kpi-val">{model_info_text.split('(')[0].strip()}</div>
                      </div>
                      <div class="kw-kpi">
                        <div class="kw-kpi-label">Parameter</div>
                        <div class="kw-kpi-val">{param_pretty}</div>
                      </div>
                      <div class="kw-kpi">
                        <div class="kw-kpi-label">Waktu Inferensi</div>
                        <div class="kw-kpi-val">{infer_sec * 1000:.0f} ms</div>
                      </div>
                      <div class="kw-kpi">
                        <div class="kw-kpi-label">Resolusi Output</div>
                        <div class="kw-kpi-val">{colorized_img.width}×{colorized_img.height}</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                dl_col1, dl_col2 = st.columns(2, gap="small")
                out_buf = io.BytesIO()
                colorized_img.save(out_buf, format="PNG")
                with dl_col1:
                    st.download_button(
                        label="⬇️ Unduh Hasil Berwarna (PNG)",
                        data=out_buf.getvalue(),
                        file_name=f"{input_name}_kromawarisan.png",
                        mime="image/png",
                        type="primary",
                        width="stretch",
                    )

                collage_buf = io.BytesIO()
                _build_collage(before_disp, colorized_img).save(collage_buf, format="PNG")
                with dl_col2:
                    st.download_button(
                        label="🖼️ Unduh Kolase Before–After (PNG)",
                        data=collage_buf.getvalue(),
                        file_name=f"{input_name}_before_after.png",
                        mime="image/png",
                        width="stretch",
                    )

                st.caption(
                    "Catatan: Warna yang dihasilkan merupakan estimasi berbasis Deep Learning pada ruang warna CIE Lab, "
                    "bukan jaminan representasi warna historis absolut."
                )

    with tab_arch:
        _render_architecture_tab()

    with tab_eval:
        _render_evaluation_and_team_tab()


if __name__ == "__main__":
    main()
