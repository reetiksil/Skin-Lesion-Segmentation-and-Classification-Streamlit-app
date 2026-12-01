"""Streamlit front end: dermoscopic lesion segmentation, optional Dull Razor hair removal, and classification."""
from __future__ import annotations

import io
import json

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Dermoscopy AI — Lesion Segmentation & Classification",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------------------------------------
# Clinical metadata & decision thresholds
# ------------------------------------------------------------------------------------------------
INFO = {
    "MEL":   dict(name="Melanoma", group="malignant", note="Malignant neoplasm of pigment-producing melanocytes; high clinical priority."),
    "NV":    dict(name="Melanocytic nevus", group="benign", note="Common benign proliferation of melanocytes (mole)."),
    "BCC":   dict(name="Basal cell carcinoma", group="malignant", note="Most common cutaneous malignancy; locally invasive, slow-growing."),
    "AKIEC": dict(name="Actinic keratosis / intraepithelial carcinoma", group="malignant", note="Sun-induced pre-malignant lesion or early squamous cell carcinoma in situ."),
    "BKL":   dict(name="Benign keratosis-like lesion", group="benign", note="Includes seborrheic keratosis, solar lentigo, and lichen planus-like keratosis."),
    "DF":    dict(name="Dermatofibroma", group="benign", note="Benign, firm dermal fibrous nodule."),
    "VASC":  dict(name="Vascular lesion", group="benign", note="Benign vascular proliferation such as cherry angioma or angiokeratoma."),
}
MALIGNANT = [k for k, v in INFO.items() if v["group"] == "malignant"]
CONCERN_LEVEL = 0.25      # Combined MEL+BCC+AKIEC threshold for elevated caution banner
LOW_CONFIDENCE = 0.50

SEG_BENCHMARKS = [
    {"Setting": "Plain, thr = 0.50", "Dice (batch-pooled)": "95.09%", "Dice (per-image)": "95.16%", "IoU (per-image)": "91.28%"},
    {"Setting": "Flip-TTA, thr = 0.50", "Dice (batch-pooled)": "95.25%", "Dice (per-image)": "95.30%", "IoU (per-image)": "91.51%"},
    {"Setting": "Flip-TTA, thr = 0.70 (app default)", "Dice (batch-pooled)": "95.45%", "Dice (per-image)": "95.54%", "IoU (per-image)": "91.90%"},
]

CLS_BENCHMARKS = [
    {"Class": "MEL", "Name": "Melanoma", "Group": "Malignant", "Precision": "0.650", "Recall": "0.717", "F1-Score": "0.682", "Support": 187},
    {"Class": "NV", "Name": "Melanocytic nevus", "Group": "Benign", "Precision": "0.929", "Recall": "0.918", "F1-Score": "0.924", "Support": 993},
    {"Class": "BCC", "Name": "Basal cell carcinoma", "Group": "Malignant", "Precision": "0.873", "Recall": "0.885", "F1-Score": "0.879", "Support": 78},
    {"Class": "AKIEC", "Name": "Actinic keratosis / intraepithelial carcinoma", "Group": "Malignant", "Precision": "0.500", "Recall": "0.710", "F1-Score": "0.587", "Support": 31},
    {"Class": "BKL", "Name": "Benign keratosis-like lesion", "Group": "Benign", "Precision": "0.775", "Recall": "0.676", "F1-Score": "0.722", "Support": 148},
    {"Class": "DF", "Name": "Dermatofibroma", "Group": "Benign", "Precision": "1.000", "Recall": "0.864", "F1-Score": "0.927", "Support": 22},
    {"Class": "VASC", "Name": "Vascular lesion", "Group": "Benign", "Precision": "0.941", "Recall": "0.941", "F1-Score": "0.941", "Support": 17},
]


# ------------------------------------------------------------------------------------------------
# Styling
# ------------------------------------------------------------------------------------------------
st.markdown(
    """
<style>
:root{
  --ink:#0f172a; --ink-soft:#334155; --muted:#64748b; --line:#e2e8f0;
  --card:#ffffff; --bg:#f5f7fa;
  --teal:#0f766e; --teal-dark:#115e59; --teal-soft:#f0fdfa; --teal-border:#99f6e4;
  --amber:#b45309; --amber-soft:#fffbeb; --amber-border:#fde68a;
  --red:#be123c; --red-soft:#fff1f2; --red-border:#fecdd3;
  --green:#047857; --green-soft:#ecfdf5; --green-border:#a7f3d0;
}
.stApp{background-color:var(--bg);}
.block-container{padding-top:1.25rem; padding-bottom:3rem; max-width:1320px;}
html, body, [class*="css"]{font-family:"Inter", "Segoe UI", system-ui, -apple-system, sans-serif; color:var(--ink);}
#MainMenu, footer{visibility:hidden;}

/* Top header bar */
.header-bar{
  background:var(--card); border:1px solid var(--line); border-radius:14px;
  padding:20px 26px; margin-bottom:16px;
  box-shadow:0 1px 3px rgba(15,23,42,.04);
  display:flex; justify-content:space-between; align-items:center; gap:20px; flex-wrap:wrap;
}
.header-eyebrow{
  font-size:.72rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase;
  color:var(--teal); margin-bottom:4px;
}
.header-title{
  margin:0; font-size:1.65rem; font-weight:800; letter-spacing:-.025em; color:var(--ink); line-height:1.15;
}
.header-sub{
  margin:5px 0 0 0; font-size:.92rem; color:var(--muted); max-width:740px; line-height:1.45;
}
.header-badges{display:flex; gap:8px; flex-wrap:wrap; align-items:center;}
.h-badge{
  background:#f8fafc; border:1px solid var(--line); color:var(--ink-soft);
  padding:5px 11px; border-radius:999px; font-size:.76rem; font-weight:600; white-space:nowrap;
}
.h-badge.accent{background:var(--teal-soft); border-color:var(--teal-border); color:var(--teal-dark);}

/* Active config strip */
.config-card{
  background:var(--card); border:1px solid var(--line); border-radius:12px;
  padding:14px 18px; height:100%; box-shadow:0 1px 2px rgba(15,23,42,.03);
}
.config-title{
  font-size:.73rem; font-weight:700; text-transform:uppercase; letter-spacing:.07em;
  color:var(--muted); margin-bottom:8px;
}
.config-row{
  display:flex; justify-content:space-between; align-items:center;
  padding:4px 0; font-size:.84rem; border-bottom:1px dashed var(--line);
}
.config-row:last-child{border-bottom:none;}
.config-row span{color:var(--muted);}
.config-row b{color:var(--ink); font-weight:600;}

/* Uploader polish */
[data-testid="stFileUploader"] section{
  border:1.5px dashed #cbd5e1; border-radius:12px; background:var(--card);
  padding:14px 18px; transition:border-color .15s ease;
}
[data-testid="stFileUploader"] section:hover{border-color:var(--teal);}

/* Alert banners */
.alert-banner{
  border-radius:10px; padding:12px 16px; font-size:.88rem; line-height:1.5;
  margin-bottom:10px; border:1px solid; border-left-width:4px;
}
.alert-banner.warn{background:var(--amber-soft); border-color:var(--amber-border); border-left-color:var(--amber); color:#78350f;}
.alert-banner.alert{background:var(--red-soft); border-color:var(--red-border); border-left-color:var(--red); color:#881337;}

/* KPI strip */
.kpi-grid{display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:12px 0 18px 0;}
.kpi{
  background:var(--card); border:1px solid var(--line); border-radius:12px;
  padding:15px 18px; box-shadow:0 1px 2px rgba(15,23,42,.03);
}
.kpi-label{font-size:.72rem; font-weight:700; text-transform:uppercase; letter-spacing:.07em; color:var(--muted);}
.kpi-val{font-size:1.55rem; font-weight:800; color:var(--ink); margin-top:4px; line-height:1.15; font-variant-numeric:tabular-nums;}
.kpi-sub{font-size:.79rem; color:var(--muted); margin-top:4px;}
@media (max-width: 960px){ .kpi-grid{grid-template-columns:repeat(2,1fr);} }
@media (max-width: 520px){ .kpi-grid{grid-template-columns:1fr;} }

/* Cards */
.panel{
  background:var(--card); border:1px solid var(--line); border-radius:14px;
  padding:20px 22px; box-shadow:0 1px 3px rgba(15,23,42,.04);
}
.panel-label{
  font-size:.73rem; font-weight:700; text-transform:uppercase; letter-spacing:.08em;
  color:var(--muted); margin-bottom:10px;
}

/* Primary diagnosis card */
.diag-code{font-size:2.35rem; font-weight:800; letter-spacing:-.03em; color:var(--ink); line-height:1.05;}
.diag-name{font-size:1.08rem; font-weight:600; color:var(--ink-soft); margin-top:3px;}
.diag-note{font-size:.89rem; color:var(--muted); margin-top:10px; line-height:1.5;}
.group-pill{
  display:inline-block; padding:4px 11px; border-radius:999px; font-size:.75rem;
  font-weight:700; margin-top:10px; border:1px solid;
}
.group-pill.malignant{background:var(--red-soft); color:var(--red); border-color:var(--red-border);}
.group-pill.benign{background:var(--green-soft); color:var(--green); border-color:var(--green-border);}

/* Risk gauge with threshold marker */
.gauge-box{margin-top:16px; padding-top:14px; border-top:1px solid var(--line);}
.gauge-head{display:flex; justify-content:space-between; font-size:.82rem; color:var(--ink-soft); margin-bottom:7px;}
.gauge-head b{color:var(--ink); font-variant-numeric:tabular-nums;}
.gauge-track{position:relative; background:#e2e8f0; border-radius:999px; height:10px; overflow:visible;}
.gauge-fill{height:100%; border-radius:999px;}
.gauge-marker{
  position:absolute; left:25%; top:-3px; width:2px; height:16px; background:#0f172a; border-radius:2px;
}
.gauge-foot{display:flex; justify-content:space-between; font-size:.72rem; color:var(--muted); margin-top:5px;}

/* Differential distribution bars */
.dist-list{display:flex; flex-direction:column; gap:11px; margin-top:4px;}
.dist-row{display:grid; grid-template-columns:205px 1fr 60px; gap:12px; align-items:center;}
.dist-name{font-weight:700; color:var(--ink); font-size:.89rem; line-height:1.2;}
.dist-sub{display:block; font-weight:500; color:var(--muted); font-size:.73rem; margin-top:2px;}
.dist-track{background:#f1f5f9; border-radius:999px; height:11px; overflow:hidden; border:1px solid #e2e8f0;}
.dist-bar{height:100%; border-radius:999px;}
.dist-bar.benign{background:#94a3b8;}
.dist-bar.malignant{background:#fda4af;}
.dist-bar.top.benign{background:linear-gradient(90deg, #0f766e, #14b8a6);}
.dist-bar.top.malignant{background:linear-gradient(90deg, #be123c, #f43f5e);}
.dist-val{text-align:right; font-weight:700; font-variant-numeric:tabular-nums; color:var(--ink); font-size:.89rem;}
.dist-foot{
  margin-top:14px; padding-top:10px; border-top:1px dashed var(--line);
  display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; font-size:.77rem; color:var(--muted);
}
@media (max-width: 640px){ .dist-row{grid-template-columns:110px 1fr 52px;} .dist-sub{display:none;} }

/* Pipeline stage headers */
.stage-card{
  background:var(--card); border:1px solid var(--line); border-radius:12px;
  padding:14px 16px; margin-bottom:10px;
}
.stage-head{display:flex; align-items:center; gap:10px; font-weight:700; font-size:.95rem; color:var(--ink);}
.stage-num{
  background:#f1f5f9; border:1px solid var(--line); color:var(--teal-dark);
  font-size:.72rem; font-weight:800; padding:2px 8px; border-radius:6px; font-variant-numeric:tabular-nums;
}
.stage-desc{font-size:.82rem; color:var(--muted); margin-top:4px; line-height:1.45;}

/* Empty state pipeline flow */
.flow-grid{display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:12px 0 18px 0;}
.flow-card{
  background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px;
  box-shadow:0 1px 2px rgba(15,23,42,.03);
}
.flow-step{font-size:.72rem; font-weight:800; color:var(--teal); letter-spacing:.08em; text-transform:uppercase;}
.flow-title{font-size:.98rem; font-weight:700; color:var(--ink); margin:5px 0 6px 0;}
.flow-text{font-size:.84rem; color:var(--muted); line-height:1.5; margin:0;}
@media (max-width: 960px){ .flow-grid{grid-template-columns:repeat(2,1fr);} }
@media (max-width: 520px){ .flow-grid{grid-template-columns:1fr;} }

/* Tabs polish */
button[data-baseweb="tab"]{font-weight:600 !important; font-size:.9rem !important;}
div[data-testid="stImage"] img{border-radius:10px; border:1px solid var(--line);}

/* Sidebar */
section[data-testid="stSidebar"]{background:#ffffff; border-right:1px solid var(--line);}
.side-title{font-size:.76rem; font-weight:700; text-transform:uppercase; letter-spacing:.08em; color:var(--muted); margin:6px 0 8px 0;}
.side-metric{display:flex; justify-content:space-between; padding:5px 0; border-bottom:1px dashed var(--line); font-size:.84rem; color:var(--ink-soft);}
.side-metric:last-child{border-bottom:none;}
.side-metric b{color:var(--ink); font-variant-numeric:tabular-nums;}

/* Disclaimer */
.disclaimer{
  margin-top:24px; padding:13px 18px; border-radius:10px;
  background:#eef2f6; border:1px solid #dbe2ea; color:#475569; font-size:.82rem; line-height:1.55;
}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------------------------
# Cached model loading & inference
# ------------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_models():
    from pipeline import load_models
    return load_models()


@st.cache_data(show_spinner=False, max_entries=12)
def analyze(file_bytes: bytes, tta: bool, use_dull_razor: bool):
    from pipeline import run_pipeline
    seg, cls = get_models()
    img = np.array(ImageOps.exif_transpose(Image.open(io.BytesIO(file_bytes))).convert("RGB"))
    return run_pipeline(seg, cls, img, tta=tta, use_dull_razor=use_dull_razor)


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def render_notices(res: dict, probs: dict[str, float], top: str, concern: float) -> None:
    notices = []
    info = INFO[top]
    conf = probs[top]
    if res["fallback"]:
        notices.append((
            "warn",
            "<b>Fallback segmentation triggered:</b> No clear lesion boundary met the segmentation threshold, so the entire frame was passed to the classifier. Interpret results with caution.",
        ))
    if conf < LOW_CONFIDENCE:
        notices.append((
            "warn",
            f"<b>Low classification confidence ({conf * 100:.1f}%):</b> Probability mass is spread across multiple categories.",
        ))
    if info["group"] == "benign" and concern >= CONCERN_LEVEL:
        notices.append((
            "alert",
            f"<b>Elevated malignant-group score ({concern * 100:.1f}%):</b> Even though {top} ({info['name']}) is the top prediction, combined probability across MEL + BCC + AKIEC exceeds the {CONCERN_LEVEL * 100:.0f}% caution threshold. Clinical evaluation is advised.",
        ))
    if info["group"] == "malignant":
        notices.append((
            "alert",
            f"<b>Clinical caution:</b> The highest-scoring category is <b>{top} — {info['name']}</b> (malignant / pre-malignant group). This prototype is not diagnostic; please have a clinician evaluate the lesion.",
        ))
    for kind, html in notices:
        st.markdown(f'<div class="alert-banner {kind}">{html}</div>', unsafe_allow_html=True)


def bars_html(probs: dict[str, float], top: str, runner_up: str) -> str:
    rows = []
    for code, prob in sorted(probs.items(), key=lambda kv: -kv[1]):
        group = INFO[code]["group"]
        top_cls = " top" if code == top else ""
        tag = "Malignant" if group == "malignant" else "Benign"
        rows.append(
            f'<div class="dist-row">'
            f'  <div class="dist-name">{code} · {tag}<span class="dist-sub">{INFO[code]["name"]}</span></div>'
            f'  <div class="dist-track"><div class="dist-bar {group}{top_cls}" style="width:{max(prob * 100, 0.8):.1f}%"></div></div>'
            f'  <div class="dist-val">{prob * 100:.1f}%</div>'
            f'</div>'
        )
    margin = (probs[top] - probs[runner_up]) * 100
    return (
        '<div class="dist-list">' + "".join(rows) + "</div>"
        f'<div class="dist-foot">'
        f'<span>Top-1 vs Top-2 margin: <b>+{margin:.1f}%</b> ({top} over {runner_up})</span>'
        f'<span>Teal = Benign · Crimson = Malignant / Pre-malignant</span>'
        f'</div>'
    )


def render_benchmarks_section() -> None:
    c_seg, c_cls = st.columns([5, 7], gap="large")
    with c_seg:
        st.markdown("#### Stage 1 — Lesion Segmentation")
        st.caption("U-Net (ResNet-34 + scSE), 50 epochs, Focal Tversky + BCE loss at 320×320 (peak val Dice: 95.14%).")
        st.dataframe(SEG_BENCHMARKS, use_container_width=True, hide_index=True)
    with c_cls:
        st.markdown("#### Stage 2 — Lesion Classification (HAM10000, n = 1,476)")
        st.caption("ConvNeXt-Tiny (`best_ema.pth`, 4x TTA) on isolated 288×288 crops (val macro-F1: 0.812; test acc: 86.2%, macro-F1: 0.809, bal. acc: 81.6%, weighted F1: 0.864).")
        st.dataframe(CLS_BENCHMARKS, use_container_width=True, hide_index=True)


# ------------------------------------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-title">Pipeline Controls</div>', unsafe_allow_html=True)
    use_dull_razor = st.toggle(
        "Dull Razor hair removal",
        value=False,
        help="Applies 17x17 cross black-hat morphology + Telea inpainting before segmentation. Disabled by default because both models were trained without hair removal; enable if dark hairs obscure the lesion.",
    )
    if use_dull_razor:
        st.caption("Note: Training & test benchmarks used Dull Razor OFF. Inspect the Segmentation tab to verify hair masking did not alter lesion pigment.")

    tta = st.toggle(
        "High-accuracy mode (4x TTA)",
        value=True,
        help="Averages predictions over 4 flipped views for both segmentation and classification (~4x slower).",
    )

    st.markdown("---")
    st.markdown('<div class="side-title">Validated Test Benchmarks</div>', unsafe_allow_html=True)
    st.markdown(
        """
<div class="panel" style="padding:12px 14px; border-radius:10px;">
  <div style="font-size:.76rem; font-weight:700; color:#0f766e; margin-bottom:4px;">Stage 1 · U-Net (ResNet-34 + scSE)</div>
  <div class="side-metric"><span>Peak Val Dice (thr = 0.50)</span><b>95.14%</b></div>
  <div class="side-metric"><span>Test Dice (per-image, TTA)</span><b>95.54%</b></div>
  <div class="side-metric"><span>Test IoU (per-image, TTA)</span><b>91.90%</b></div>
  <div class="side-metric"><span>Validation-tuned thr</span><b>0.70</b></div>
  <div style="font-size:.76rem; font-weight:700; color:#0f766e; margin:10px 0 4px 0;">Stage 2 · ConvNeXt-Tiny (n = 1,476, 4x TTA)</div>
  <div class="side-metric"><span>Val macro-F1 (4x TTA)</span><b>0.812</b></div>
  <div class="side-metric"><span>Test accuracy</span><b>86.2%</b></div>
  <div class="side-metric"><span>Test macro-F1</span><b>0.809</b></div>
  <div class="side-metric"><span>Balanced accuracy</span><b>81.6%</b></div>
  <div class="side-metric"><span>Melanoma recall</span><b>71.7%</b></div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("---")
    with st.expander("HAM10000 Class Scope"):
        for code, meta in INFO.items():
            grp = "Malignant / Pre-malignant" if meta["group"] == "malignant" else "Benign"
            st.markdown(f"**{code}** — {meta['name']} *({grp})*")


# ------------------------------------------------------------------------------------------------
# Header & Upload Strip
# ------------------------------------------------------------------------------------------------
st.markdown(
    """
<div class="header-bar">
  <div>
    <div class="header-eyebrow">Dermoscopic Image Analysis Workstation</div>
    <h1 class="header-title">Skin Lesion Segmentation &amp; Classification</h1>
    <p class="header-sub">Two-stage deep learning pipeline: U-Net (ResNet-34 + scSE) isolates the lesion boundary, then ConvNeXt-Tiny classifies the isolated crop across 7 HAM10000 categories.</p>
  </div>
  <div class="header-badges">
    <span class="h-badge accent">Stage 1: 95.14% Val · 95.54% Test Dice</span>
    <span class="h-badge accent">Stage 2: 86.2% Acc · 0.809 F1</span>
    <span class="h-badge">Research Prototype</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

u_col, cfg_col = st.columns([8, 4], gap="medium")
with u_col:
    up = st.file_uploader(
        "Upload dermoscopic image (JPG, JPEG, PNG — max 20 MB)",
        type=["jpg", "jpeg", "png"],
    )
with cfg_col:
    st.markdown(
        f"""
<div class="config-card">
  <div class="config-title">Active Inference Profile</div>
  <div class="config-row"><span>Dull Razor hair removal</span><b>{"Enabled (pre-seg)" if use_dull_razor else "Off (matches training)"}</b></div>
  <div class="config-row"><span>Test-time augmentation</span><b>{"4x Flip-TTA" if tta else "Single view"}</b></div>
  <div class="config-row"><span>Segmentation threshold</span><b>0.70 (with fallback)</b></div>
  <div class="config-row"><span>Resolutions</span><b>320px seg · 288px cls</b></div>
</div>
""",
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------------------------------------
# Empty state
# ------------------------------------------------------------------------------------------------
if up is None:
    st.markdown(
        """
<div class="flow-grid">
  <div class="flow-card">
    <div class="flow-step">Step 01 · Input</div>
    <div class="flow-title">Upload &amp; Optional Hair Removal</div>
    <p class="flow-text">Accepts JPG/PNG dermoscopy frames up to 1280px. Optional Dull Razor inpainting removes occluding dark hairs prior to segmentation.</p>
  </div>
  <div class="flow-card">
    <div class="flow-step">Step 02 · Segmentation</div>
    <div class="flow-title">U-Net (ResNet-34 + scSE)</div>
    <p class="flow-text">Predicts the lesion probability map at 320×320, retains the largest connected component, fills holes, and retains a thin border rim.</p>
  </div>
  <div class="flow-card">
    <div class="flow-step">Step 03 · Isolation</div>
    <div class="flow-title">Background Removal</div>
    <p class="flow-text">Blacks out surrounding skin and crops a square region with 10% margin so non-lesion artifacts cannot bias the classifier.</p>
  </div>
  <div class="flow-card">
    <div class="flow-step">Step 04 · Classification</div>
    <div class="flow-title">ConvNeXt-Tiny (7 Classes)</div>
    <p class="flow-text">Scores the isolated 288×288 lesion crop across MEL, NV, BCC, AKIEC, BKL, DF, and VASC and flags elevated malignant-group probability.</p>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
    with st.expander("View Model Validation & Test Benchmarks", expanded=False):
        render_benchmarks_section()

    st.markdown(
        '<div class="disclaimer"><b>Clinical Disclaimer:</b> This application is a research prototype trained on the HAM10000 dataset. It is not a cleared medical device and cannot diagnose any condition. Probabilities represent model scores rather than clinical risk. Consult a qualified dermatologist for any concerning skin lesion.</div>',
        unsafe_allow_html=True,
    )
    st.stop()


# ------------------------------------------------------------------------------------------------
# Inference execution
# ------------------------------------------------------------------------------------------------
file_bytes = up.getvalue()
try:
    with st.status("Running diagnostic pipeline...", expanded=False) as status:
        status.update(label="Loading U-Net & ConvNeXt-Tiny models...")
        get_models()
        status.update(label="Processing image, segmenting lesion, and classifying...")
        res = analyze(file_bytes, tta=tta, use_dull_razor=use_dull_razor)
        status.update(label="Analysis complete", state="complete")
except Exception as e:      # noqa: BLE001
    st.error(f"Analysis failed: {e}")
    st.stop()

probs = res["probs"]
ranked = sorted(probs, key=probs.get, reverse=True)
top, runner_up = ranked[0], ranked[1]
conf = probs[top]
margin = conf - probs[runner_up]
concern = sum(probs[k] for k in MALIGNANT)
info = INFO[top]
total_time = res["seconds_hair"] + res["seconds_seg"] + res["seconds_cls"]

# Clinical caution banners
render_notices(res, probs, top, concern)

# KPI summary strip
area_txt = "Fallback (100%)" if res["fallback"] else f"{res['area_frac'] * 100:.1f}%"
hair_sub = f"Hair removed: {res['hair_frac'] * 100:.2f}% · " if res["used_dull_razor"] else ""
st.markdown(
    f"""
<div class="kpi-grid">
  <div class="kpi">
    <div class="kpi-label">Primary Prediction</div>
    <div class="kpi-val">{top}</div>
    <div class="kpi-sub">{info["name"]}</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Model Confidence</div>
    <div class="kpi-val">{conf * 100:.1f}%</div>
    <div class="kpi-sub">Margin over {runner_up}: +{margin * 100:.1f}%</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Malignant Group Score</div>
    <div class="kpi-val">{concern * 100:.1f}%</div>
    <div class="kpi-sub">MEL + BCC + AKIEC (caution &ge; {CONCERN_LEVEL * 100:.0f}%)</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Segmented Lesion Area</div>
    <div class="kpi-val">{area_txt}</div>
    <div class="kpi-sub">{hair_sub}Runtime: {total_time:.2f}s ({res["device"]})</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------------------------
# Main Analysis Tabs
# ------------------------------------------------------------------------------------------------
tab_diag, tab_pipe, tab_bench, tab_export = st.tabs([
    "Diagnostic Summary",
    "Segmentation & Preprocessing",
    "Validation & Benchmarks",
    "Exports & Class Guide",
])

with tab_diag:
    left, right = st.columns([5, 7], gap="large")
    with left:
        group_txt = "Malignant / pre-malignant group" if info["group"] == "malignant" else "Benign group"
        meter_color = "#be123c" if concern >= CONCERN_LEVEL else "#0f766e"
        st.markdown(
            f"""
<div class="panel">
  <div class="panel-label">Most Likely Diagnostic Category</div>
  <div class="diag-code">{top}</div>
  <div class="diag-name">{info["name"]}</div>
  <span class="group-pill {info["group"]}">{group_txt}</span>
  <div class="diag-note">{info["note"]}</div>
  <div class="gauge-box">
    <div class="gauge-head"><span>Combined malignant-group score</span><b>{concern * 100:.1f}%</b></div>
    <div class="gauge-track">
      <div class="gauge-fill" style="width:{min(max(concern * 100, 1.0), 100.0):.1f}%; background:{meter_color};"></div>
      <div class="gauge-marker" title="25% caution threshold"></div>
    </div>
    <div class="gauge-foot"><span>0%</span><span>25% caution marker</span><span>100%</span></div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        v1, v2 = st.columns(2, gap="small")
        with v1:
            st.caption("Segmented lesion boundary")
            st.image(res["overlay"], use_container_width=True)
        with v2:
            st.caption("Isolated classifier crop (288×288)")
            st.image(res["crop"], use_container_width=True)

    with right:
        st.markdown(
            f'<div class="panel">'
            f'<div class="panel-label">Differential Class Probability Distribution</div>'
            f'{bars_html(probs, top, runner_up)}'
            f'</div>',
            unsafe_allow_html=True,
        )

with tab_pipe:
    if res["used_dull_razor"]:
        st.markdown("#### Stage A — Dull Razor Hair Removal (Preprocessing)")
        h1, h2, h3 = st.columns(3, gap="large")
        with h1:
            st.markdown('<div class="stage-card"><div class="stage-head"><span class="stage-num">01</span>Original Input</div>'
                        '<div class="stage-desc">EXIF-oriented RGB input (max side 1280 px).</div></div>', unsafe_allow_html=True)
            st.image(res["raw_image"], use_container_width=True)
        with h2:
            st.markdown(f'<div class="stage-card"><div class="stage-head"><span class="stage-num">02</span>Detected Hair Mask</div>'
                        f'<div class="stage-desc">17×17 cross black-hat (thr 10): {res["hair_frac"] * 100:.2f}% pixels flagged.</div></div>', unsafe_allow_html=True)
            st.image(res["hair_mask"], use_container_width=True, clamp=True)
        with h3:
            st.markdown('<div class="stage-card"><div class="stage-head"><span class="stage-num">03</span>Inpainted Result</div>'
                        '<div class="stage-desc">Telea inpainting applied before segmentation.</div></div>', unsafe_allow_html=True)
            st.image(res["image"], use_container_width=True)
        st.markdown("---")
        st.markdown("#### Stage B — Lesion Segmentation & Isolation")

    s1, s2, s3 = st.columns(3, gap="large")
    n_offset = 3 if res["used_dull_razor"] else 0
    with s1:
        st.markdown(f'<div class="stage-card"><div class="stage-head"><span class="stage-num">0{n_offset + 1}</span>Lesion Contour</div>'
                    '<div class="stage-desc">Predicted boundary overlaid on the segmented image.</div></div>', unsafe_allow_html=True)
        st.image(res["overlay"], use_container_width=True)
    with s2:
        st.markdown(f'<div class="stage-card"><div class="stage-head"><span class="stage-num">0{n_offset + 2}</span>Binary Mask</div>'
                    '<div class="stage-desc">Largest connected component with holes filled + border rim.</div></div>', unsafe_allow_html=True)
        st.image(res["mask"], use_container_width=True, clamp=True)
    with s3:
        st.markdown(f'<div class="stage-card"><div class="stage-head"><span class="stage-num">0{n_offset + 3}</span>Isolated Classifier Input</div>'
                    '<div class="stage-desc">Black-background square crop resized to 288×288 px.</div></div>', unsafe_allow_html=True)
        st.image(res["crop"], use_container_width=True)

    st.markdown("---")
    thr = "whole image (fallback)" if res["threshold"] is None else f"{res['threshold']:.2f}"
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Mask threshold", thr)
    m2.metric("Input resolution", f"{res['image'].shape[1]} × {res['image'].shape[0]}")
    m3.metric("Dull Razor time", f"{res['seconds_hair']:.2f} s" if res["used_dull_razor"] else "Off")
    m4.metric("Segmentation time", f"{res['seconds_seg']:.2f} s")
    m5.metric("Classification time", f"{res['seconds_cls']:.2f} s")

with tab_bench:
    render_benchmarks_section()
    st.markdown("---")
    st.caption("Inference configuration: U-Net (ResNet-34 + scSE) at 320×320 with validation-tuned threshold 0.70 → square crop (320→288 px) → ConvNeXt-Tiny.")

with tab_export:
    st.markdown("#### Download Analysis Artifacts")
    csv = "category,name,group,probability\n" + "\n".join(
        f"{k},{INFO[k]['name']},{INFO[k]['group']},{v:.5f}"
        for k, v in sorted(probs.items(), key=lambda kv: -kv[1])
    )
    report = json.dumps(
        {
            "filename": up.name,
            "settings": {"tta": tta, "dull_razor": use_dull_razor},
            "top_prediction": {"code": top, "name": info["name"], "group": info["group"], "probability": round(conf, 5)},
            "malignant_group_score": round(concern, 5),
            "lesion_area_fraction": round(res["area_frac"], 5),
            "segmentation_threshold": res["threshold"],
            "fallback_used": res["fallback"],
            "probabilities": {k: round(v, 5) for k, v in sorted(probs.items(), key=lambda kv: -kv[1])},
        },
        indent=2,
    )

    d1, d2, d3, d4, d5 = st.columns(5, gap="small")
    d1.download_button("Overlay (PNG)", png_bytes(res["overlay"]), "lesion_overlay.png", "image/png", use_container_width=True)
    d2.download_button("Binary Mask (PNG)", png_bytes(res["mask"]), "lesion_mask.png", "image/png", use_container_width=True)
    d3.download_button("Isolated Crop (PNG)", png_bytes(res["crop"]), "lesion_isolated.png", "image/png", use_container_width=True)
    d4.download_button("Probabilities (CSV)", csv, "probabilities.csv", "text/csv", use_container_width=True)
    d5.download_button("Report (JSON)", report, "diagnostic_report.json", "application/json", use_container_width=True)

    if res["used_dull_razor"] and res["hair_mask"] is not None:
        h_d1, h_d2, _ = st.columns([2, 2, 6], gap="small")
        h_d1.download_button("Hair Mask (PNG)", png_bytes(res["hair_mask"]), "hair_mask.png", "image/png", use_container_width=True)
        h_d2.download_button("Hair-Removed (PNG)", png_bytes(res["image"]), "hair_removed.png", "image/png", use_container_width=True)

    st.markdown("---")
    st.markdown("#### HAM10000 Class Reference")
    ref_rows = [
        {
            "Code": code,
            "Category": meta["name"],
            "Group": "Malignant / Pre-malignant" if meta["group"] == "malignant" else "Benign",
            "Probability": f"{probs[code] * 100:.1f}%",
            "Clinical Description": meta["note"],
        }
        for code, meta in sorted(INFO.items(), key=lambda kv: -probs[kv[0]])
    ]
    st.dataframe(ref_rows, use_container_width=True, hide_index=True)

st.markdown(
    '<div class="disclaimer"><b>Clinical Disclaimer:</b> This application is a research prototype trained on the HAM10000 dataset. It is not a medical device and cannot diagnose any condition. Probabilities are model scores rather than clinical risk. Consult a qualified dermatologist or clinician if you are concerned about a skin lesion.</div>',
    unsafe_allow_html=True,
)
