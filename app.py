"""Streamlit front end: upload a dermoscopic image -> segmentation -> lesion isolation -> classification."""
from __future__ import annotations

import io

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Skin Lesion Analyzer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------------------------------------
# Class metadata & thresholds
# ------------------------------------------------------------------------------------------------
INFO = {
    "MEL":   dict(name="Melanoma", group="malignant", note="Serious skin cancer arising from pigment-producing melanocytes."),
    "NV":    dict(name="Melanocytic nevus", group="benign", note="Common benign mole composed of pigment cells."),
    "BCC":   dict(name="Basal cell carcinoma", group="malignant", note="Most common skin cancer; typically slow-growing and rarely metastasizes."),
    "AKIEC": dict(name="Actinic keratosis / intraepithelial carcinoma", group="malignant", note="Sun-induced lesion that can be pre-cancerous or early in-situ carcinoma."),
    "BKL":   dict(name="Benign keratosis-like lesion", group="benign", note="Includes seborrheic keratosis, solar lentigo, and lichen planus-like keratosis."),
    "DF":    dict(name="Dermatofibroma", group="benign", note="Harmless, firm fibrous skin nodule."),
    "VASC":  dict(name="Vascular lesion", group="benign", note="Benign blood-vessel lesions such as cherry angiomas or pyogenic granulomas."),
}
MALIGNANT = [k for k, v in INFO.items() if v["group"] == "malignant"]
CONCERN_LEVEL = 0.25      # combined MEL+BCC+AKIEC probability above which a caution banner is shown
LOW_CONFIDENCE = 0.50


# ------------------------------------------------------------------------------------------------
# Styling
# ------------------------------------------------------------------------------------------------
st.markdown(
    """
<style>
:root{
  --ink:#16202a; --muted:#5b6b7b; --line:#dfe6ee; --card:#ffffff; --bg:#f4f7fa;
  --teal:#0f766e; --teal-dark:#0b4f49; --teal-soft:#dcf4f0;
  --amber:#b45309; --amber-soft:#fef3c7;
  --red:#b42318; --red-soft:#fee4e2;
  --green:#166534; --green-soft:#dcfce7;
}
.block-container{padding-top:1.25rem; padding-bottom:3rem; max-width:1280px;}
html, body, [class*="css"]{font-family: Inter, "Segoe UI", system-ui, -apple-system, sans-serif;}
#MainMenu, footer{visibility:hidden;}

/* Header */
.topbar{
  background:linear-gradient(125deg, #09353e 0%, #0f766e 60%, #149e90 100%);
  border-radius:18px; padding:26px 32px; color:#fff; margin-bottom:20px;
  box-shadow:0 10px 28px rgba(15,118,110,.18);
  display:flex; justify-content:space-between; align-items:flex-end; gap:20px; flex-wrap:wrap;
}
.topbar h1{margin:0 0 6px 0; font-size:1.9rem; font-weight:800; letter-spacing:-.025em; color:#fff;}
.topbar p{margin:0; font-size:.97rem; color:#d8f3ef; max-width:720px; line-height:1.5;}
.chips{display:flex; gap:8px; flex-wrap:wrap; margin-top:14px;}
.chip{background:rgba(255,255,255,.15); border:1px solid rgba(255,255,255,.26); color:#fff;
      padding:4px 12px; border-radius:999px; font-size:.78rem; font-weight:600;}

/* Cards & KPIs */
.card{background:var(--card); border:1px solid var(--line); border-radius:16px; padding:20px 22px;
      box-shadow:0 1px 3px rgba(16,24,40,.04);}
.kpi-grid{display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:14px 0 18px 0;}
.kpi{background:var(--card); border:1px solid var(--line); border-radius:14px; padding:14px 18px;
     box-shadow:0 1px 2px rgba(16,24,40,.03);}
.kpi-label{font-size:.74rem; font-weight:700; text-transform:uppercase; letter-spacing:.06em; color:var(--muted);}
.kpi-val{font-size:1.55rem; font-weight:800; color:var(--ink); margin-top:4px; line-height:1.15;}
.kpi-sub{font-size:.8rem; color:var(--muted); margin-top:3px;}
@media (max-width: 900px){ .kpi-grid{grid-template-columns:repeat(2,1fr);} }
@media (max-width: 520px){ .kpi-grid{grid-template-columns:1fr;} }

/* Diagnosis card */
.pred-label{color:var(--muted); font-size:.75rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase;}
.pred-code{font-size:2.4rem; font-weight:800; letter-spacing:-.03em; color:var(--ink); line-height:1.05; margin-top:4px;}
.pred-name{font-size:1.08rem; font-weight:600; color:var(--ink); margin-top:2px;}
.pred-note{color:var(--muted); font-size:.9rem; margin-top:10px; line-height:1.5;}
.pill{display:inline-block; padding:4px 11px; border-radius:999px; font-size:.76rem; font-weight:700; margin-top:10px;}
.pill.malignant{background:var(--red-soft); color:var(--red);}
.pill.benign{background:var(--green-soft); color:var(--green);}

/* Malignant group meter */
.meter-wrap{margin-top:16px; padding-top:14px; border-top:1px dashed var(--line);}
.meter-head{display:flex; justify-content:space-between; font-size:.82rem; font-weight:600; color:var(--muted); margin-bottom:6px;}
.meter-head b{color:var(--ink);}
.meter-track{background:#edf1f5; border-radius:999px; height:10px; overflow:hidden;}
.meter-fill{height:100%; border-radius:999px;}

/* Probability bars */
.bars{display:flex; flex-direction:column; gap:11px; margin-top:6px;}
.row{display:grid; grid-template-columns:185px 1fr 58px; gap:12px; align-items:center;}
.lab{font-weight:700; color:var(--ink); font-size:.9rem; line-height:1.2;}
.lab span{display:block; font-weight:500; color:var(--muted); font-size:.73rem; margin-top:1px;}
.track{background:#edf1f5; border-radius:999px; height:11px; overflow:hidden;}
.bar{height:100%; border-radius:999px;}
.bar.benign{background:#94b0c7;}
.bar.malignant{background:#e18b82;}
.bar.top.benign{background:linear-gradient(90deg, #0f766e, #14b8a6);}
.bar.top.malignant{background:linear-gradient(90deg, #b42318, #ef4444);}
.val{text-align:right; font-weight:700; font-variant-numeric:tabular-nums; color:var(--ink); font-size:.9rem;}
@media (max-width: 640px){ .row{grid-template-columns:105px 1fr 52px;} .lab span{display:none;} }

/* Pipeline step headers */
.step-title{display:flex; align-items:center; gap:10px; font-weight:700; color:var(--ink); margin:4px 0 6px 0;}
.step-num{width:25px; height:25px; border-radius:50%; background:var(--teal); color:#fff; font-size:.78rem;
          display:inline-flex; align-items:center; justify-content:center; font-weight:700;}
.step-sub{color:var(--muted); font-size:.84rem; margin:-2px 0 10px 35px;}

/* Empty state */
.how{display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin-top:10px;}
.how .card h4{margin:8px 0 4px 0; color:var(--ink); font-size:1rem;}
.how .card p{margin:0; color:var(--muted); font-size:.88rem; line-height:1.5;}
.how .ico{font-size:1.5rem;}
@media (max-width: 820px){ .how{grid-template-columns:1fr;} }

/* Notices & disclaimer */
.notice{border-radius:12px; padding:12px 16px; font-size:.89rem; line-height:1.5; margin-bottom:10px; border:1px solid;}
.notice.warn{background:var(--amber-soft); border-color:#f5d08a; color:#78350f;}
.notice.alert{background:var(--red-soft); border-color:#f5b7b1; color:#7a1a12;}
.disclaimer{margin-top:22px; padding:14px 18px; border-radius:12px; background:#eaf0f6; color:#425261; font-size:.83rem; line-height:1.55;}

/* Sidebar & uploader */
section[data-testid="stSidebar"]{background:#ffffff; border-right:1px solid var(--line);}
.side-h{font-weight:700; font-size:.95rem; color:var(--ink); margin:4px 0 8px 0;}
.metric{display:flex; justify-content:space-between; padding:6px 0; border-bottom:1px dashed var(--line); font-size:.86rem; color:var(--muted);}
.metric b{color:var(--ink);}
[data-testid="stFileUploader"] section{border:2px dashed #b4c4d4; border-radius:16px; background:#fff; padding:22px;}
[data-testid="stFileUploader"] section:hover{border-color:var(--teal);}
div[data-testid="stImage"] img{border-radius:12px;}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------------------------
# Model loading & inference helpers
# ------------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_models():
    from pipeline import load_models
    return load_models()


@st.cache_data(show_spinner=False, max_entries=8)
def analyze(file_bytes: bytes, tta: bool):
    from pipeline import run_pipeline
    seg, cls = get_models()
    img = np.array(ImageOps.exif_transpose(Image.open(io.BytesIO(file_bytes))).convert("RGB"))
    return run_pipeline(seg, cls, img, tta=tta)


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def bars_html(probs: dict[str, float], top: str) -> str:
    rows = []
    for code, prob in sorted(probs.items(), key=lambda kv: -kv[1]):
        group = INFO[code]["group"]
        top_cls = " top" if code == top else ""
        rows.append(
            f'<div class="row">'
            f'  <div class="lab">{code}<span>{INFO[code]["name"]}</span></div>'
            f'  <div class="track"><div class="bar {group}{top_cls}" style="width:{max(prob * 100, 0.8):.1f}%"></div></div>'
            f'  <div class="val">{prob * 100:.1f}%</div>'
            f'</div>'
        )
    return '<div class="bars">' + "".join(rows) + "</div>"


def render_notices(res: dict, probs: dict[str, float], top: str, concern: float) -> None:
    notices = []
    info = INFO[top]
    conf = probs[top]
    if res["fallback"]:
        notices.append((
            "warn",
            "<b>Fallback mode:</b> No clear lesion boundary was detected, so the full image was passed to the classifier. Treat this output as low reliability.",
        ))
    if conf < LOW_CONFIDENCE:
        notices.append((
            "warn",
            f"<b>Low confidence:</b> Top class probability is {conf * 100:.1f}%, indicating multiple plausible categories.",
        ))
    if info["group"] == "benign" and concern >= CONCERN_LEVEL:
        notices.append((
            "alert",
            f"<b>Elevated malignant-group score ({concern * 100:.1f}%):</b> Although the top prediction is benign ({top}), combined probability across MEL + BCC + AKIEC exceeds {CONCERN_LEVEL * 100:.0f}%. Please consult a clinician.",
        ))
    if info["group"] == "malignant":
        notices.append((
            "alert",
            f"<b>Clinical caution:</b> The top prediction ({top} — {info['name']}) falls in the malignant/pre-malignant group. This prototype cannot confirm a diagnosis; please have a clinician evaluate the lesion.",
        ))
    for kind, html in notices:
        st.markdown(f'<div class="notice {kind}">{html}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-h">Inference Settings</div>', unsafe_allow_html=True)
    tta = st.toggle(
        "High-accuracy mode (4x TTA)",
        value=True,
        help="Averages predictions across 4 flipped views for both segmentation and classification (~4x slower).",
    )
    st.markdown("---")
    st.markdown('<div class="side-h">Model Benchmarks</div>', unsafe_allow_html=True)
    st.markdown(
        """
<div style="color:#5b6b7b;font-size:.83rem;line-height:1.45;margin-bottom:8px">
<b>Stage 1 — Segmentation</b><br>
U-Net (ResNet-34 + scSE) · Focal Tversky + BCE
</div>
<div class="metric"><span>Test Dice (per-image)</span><b>95.54%</b></div>
<div class="metric"><span>Test IoU (per-image)</span><b>91.90%</b></div>
<div class="metric"><span>Tuned threshold (Flip-TTA)</span><b>0.70</b></div>
<div style="color:#5b6b7b;font-size:.83rem;line-height:1.45;margin:12px 0 8px 0">
<b>Stage 2 — Classification (HAM10000, n=1,476)</b><br>
ConvNeXt-Tiny · lesion-grouped test split
</div>
<div class="metric"><span>Test accuracy</span><b>86.2%</b></div>
<div class="metric"><span>Test macro-F1</span><b>0.809</b></div>
<div class="metric"><span>Balanced accuracy</span><b>81.6%</b></div>
<div class="metric"><span>Melanoma recall</span><b>71.7%</b></div>
<div style="color:#5b6b7b;font-size:.75rem;margin-top:8px;line-height:1.45">
Measured on held-out test splits. Images from different dermatoscopes or lighting conditions may perform differently.
</div>
""",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    with st.expander("7-Class Reference"):
        for code, meta in INFO.items():
            tag = "Malignant / Pre-malignant" if meta["group"] == "malignant" else "Benign"
            st.markdown(f"**{code}** — {meta['name']} *({tag})*")


# ------------------------------------------------------------------------------------------------
# Header & Upload
# ------------------------------------------------------------------------------------------------
st.markdown(
    """
<div class="topbar">
  <div>
    <h1>Skin Lesion Analyzer</h1>
    <p>Two-stage dermoscopic analysis: U-Net isolates the lesion from surrounding skin, then ConvNeXt-Tiny classifies only the segmented lesion across 7 HAM10000 categories.</p>
    <div class="chips">
      <span class="chip">Segmentation: U-Net (ResNet-34)</span>
      <span class="chip">Classifier: ConvNeXt-Tiny</span>
      <span class="chip">Research Prototype — Not a Medical Device</span>
    </div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

up = st.file_uploader("Upload a dermoscopic image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])


# ------------------------------------------------------------------------------------------------
# Empty state
# ------------------------------------------------------------------------------------------------
if up is None:
    st.markdown(
        """
<div class="how">
  <div class="card"><div class="ico">🖼️</div><h4>1. Upload dermoscopy image</h4>
    <p>Drop in a JPG or PNG dermoscopic photo with a single lesion centered in the frame.</p></div>
  <div class="card"><div class="ico">✂️</div><h4>2. Segment &amp; isolate</h4>
    <p>U-Net predicts the lesion mask and blacks out healthy skin so background artifacts don't bias classification.</p></div>
  <div class="card"><div class="ico">🔬</div><h4>3. Classify 7 categories</h4>
    <p>ConvNeXt-Tiny scores the isolated crop across MEL, NV, BCC, AKIEC, BKL, DF, and VASC.</p></div>
</div>
<div class="disclaimer"><b>Important:</b> This tool is a research prototype trained on a public dataset. It is not a medical device and cannot diagnose any condition. If you are concerned about a skin lesion, consult a qualified dermatologist or clinician.</div>
""",
        unsafe_allow_html=True,
    )
    st.stop()


# ------------------------------------------------------------------------------------------------
# Run pipeline
# ------------------------------------------------------------------------------------------------
file_bytes = up.getvalue()
try:
    with st.status("Running two-stage analysis...", expanded=False) as status:
        status.update(label="Loading models (downloads weights on first run if needed)...")
        get_models()
        status.update(label="Segmenting lesion and classifying...")
        res = analyze(file_bytes, tta)
        status.update(label="Analysis complete", state="complete")
except Exception as e:      # noqa: BLE001
    st.error(f"Analysis failed: {e}")
    st.stop()

probs = res["probs"]
top = max(probs, key=probs.get)
conf = probs[top]
concern = sum(probs[k] for k in MALIGNANT)
info = INFO[top]
total_time = res["seconds_seg"] + res["seconds_cls"]

# Clinical notices at top so high-priority warnings are immediately visible
render_notices(res, probs, top, concern)

# KPI summary strip
area_txt = "Fallback (100%)" if res["fallback"] else f"{res['area_frac'] * 100:.1f}%"
st.markdown(
    f"""
<div class="kpi-grid">
  <div class="kpi">
    <div class="kpi-label">Top Prediction</div>
    <div class="kpi-val">{top}</div>
    <div class="kpi-sub">{info["name"]}</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Model Confidence</div>
    <div class="kpi-val">{conf * 100:.1f}%</div>
    <div class="kpi-sub">{"High-accuracy 4x TTA" if tta else "Single-view pass"}</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Malignant Group Score</div>
    <div class="kpi-val">{concern * 100:.1f}%</div>
    <div class="kpi-sub">MEL + BCC + AKIEC combined</div>
  </div>
  <div class="kpi">
    <div class="kpi-label">Lesion Area</div>
    <div class="kpi-val">{area_txt}</div>
    <div class="kpi-sub">Runtime: {total_time:.2f}s ({res["device"]})</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------------------------
# Tabbed Workspace
# ------------------------------------------------------------------------------------------------
tab_diag, tab_pipe, tab_export, tab_bench = st.tabs([
    "Classification & Breakdown",
    "Segmentation & Pipeline",
    "Exports & Class Guide",
    "Model Benchmarks",
])

with tab_diag:
    left, right = st.columns([5, 7], gap="large")
    with left:
        group_txt = "Malignant / pre-malignant group" if info["group"] == "malignant" else "Benign group"
        meter_color = "#b42318" if concern >= CONCERN_LEVEL else "#0f766e"
        st.markdown(
            f"""
<div class="card">
  <div class="pred-label">Most likely category</div>
  <div class="pred-code">{top}</div>
  <div class="pred-name">{info["name"]}</div>
  <span class="pill {info["group"]}">{group_txt}</span>
  <div class="pred-note">{info["note"]}</div>
  <div class="meter-wrap">
    <div class="meter-head"><span>Combined malignant-group score</span><b>{concern * 100:.1f}%</b></div>
    <div class="meter-track"><div class="meter-fill" style="width:{min(max(concern * 100, 1.0), 100.0):.1f}%;background:{meter_color};"></div></div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.markdown("&nbsp;")
        p1, p2 = st.columns(2, gap="small")
        with p1:
            st.caption("Segmented lesion")
            st.image(res["overlay"], use_container_width=True)
        with p2:
            st.caption("Classifier input")
            st.image(res["crop"], use_container_width=True)

    with right:
        st.markdown(
            f'<div class="card">'
            f'<div class="pred-label" style="margin-bottom:10px">Probability distribution (teal = benign, red = malignant/pre-malignant)</div>'
            f'{bars_html(probs, top)}'
            f'</div>',
            unsafe_allow_html=True,
        )

with tab_pipe:
    c1, c2, c3 = st.columns(3, gap="large")
    with c1:
        st.markdown('<div class="step-title"><span class="step-num">1</span>Lesion Contour</div>'
                    '<div class="step-sub">Predicted boundary overlaid on input</div>', unsafe_allow_html=True)
        st.image(res["overlay"], use_container_width=True)
    with c2:
        st.markdown('<div class="step-title"><span class="step-num">2</span>Binary Mask</div>'
                    '<div class="step-sub">Largest connected component, holes filled</div>', unsafe_allow_html=True)
        st.image(res["mask"], use_container_width=True, clamp=True)
    with c3:
        st.markdown('<div class="step-title"><span class="step-num">3</span>Isolated Crop</div>'
                    '<div class="step-sub">Black-background square crop for ConvNeXt</div>', unsafe_allow_html=True)
        st.image(res["crop"], use_container_width=True)

    st.markdown("---")
    thr = "whole image (fallback)" if res["threshold"] is None else f'{res["threshold"]:.2f}'
    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Mask threshold", thr)
    t2.metric("Input size", f"{res['image'].shape[1]} × {res['image'].shape[0]} px")
    t3.metric("Segmentation time", f"{res['seconds_seg']:.2f} s")
    t4.metric("Classification time", f"{res['seconds_cls']:.2f} s")
    st.caption("Pipeline config: U-Net (ResNet-34 + scSE) at 320×320 with validation-tuned threshold 0.70 → square lesion crop (320→288 px) → ConvNeXt-Tiny.")

with tab_export:
    st.markdown("#### Download analysis outputs")
    d1, d2, d3, d4 = st.columns(4, gap="medium")
    d1.download_button("Lesion overlay (PNG)", png_bytes(res["overlay"]), "lesion_overlay.png", "image/png", use_container_width=True)
    d2.download_button("Binary mask (PNG)", png_bytes(res["mask"]), "lesion_mask.png", "image/png", use_container_width=True)
    d3.download_button("Isolated lesion (PNG)", png_bytes(res["crop"]), "lesion_isolated.png", "image/png", use_container_width=True)
    csv = "category,name,group,probability\n" + "\n".join(
        f"{k},{INFO[k]['name']},{INFO[k]['group']},{v:.5f}"
        for k, v in sorted(probs.items(), key=lambda kv: -kv[1])
    )
    d4.download_button("Probabilities (CSV)", csv, "probabilities.csv", "text/csv", use_container_width=True)

    st.markdown("---")
    st.markdown("#### HAM10000 Class Reference")
    ref_rows = [
        {
            "Code": code,
            "Category": meta["name"],
            "Group": "Malignant / Pre-malignant" if meta["group"] == "malignant" else "Benign",
            "Probability": f"{probs[code] * 100:.1f}%",
            "Description": meta["note"],
        }
        for code, meta in sorted(INFO.items(), key=lambda kv: -probs[kv[0]])
    ]
    st.dataframe(ref_rows, use_container_width=True, hide_index=True)

with tab_bench:
    st.markdown("#### Stage 1: Lesion Segmentation (U-Net ResNet-34 + scSE)")
    st.caption("Trained for 50 epochs with Focal Tversky + BCE loss at 320×320 resolution; threshold tuned on the validation set.")
    seg_rows = [
        {"Setting": "Plain, thr = 0.50", "Dice (batch-pooled)": "95.09%", "Dice (per-image)": "95.16%", "IoU (per-image)": "91.28%"},
        {"Setting": "Flip-TTA, thr = 0.50", "Dice (batch-pooled)": "95.25%", "Dice (per-image)": "95.30%", "IoU (per-image)": "91.51%"},
        {"Setting": "Flip-TTA, thr = 0.70 (app default)", "Dice (batch-pooled)": "95.45%", "Dice (per-image)": "95.54%", "IoU (per-image)": "91.90%"},
    ]
    st.dataframe(seg_rows, use_container_width=True, hide_index=True)

    st.markdown("#### Stage 2: Lesion Classification (ConvNeXt-Tiny on HAM10000, n = 1,476)")
    st.caption("Evaluated on a lesion-grouped held-out test set at 288×288 input resolution (overall accuracy: 86.2%, macro-F1: 0.809, balanced accuracy: 81.6%).")
    cls_rows = [
        {"Class": "MEL", "Name": "Melanoma", "Precision": "0.650", "Recall": "0.717", "F1-Score": "0.682", "Support": 187},
        {"Class": "NV", "Name": "Melanocytic nevus", "Precision": "0.929", "Recall": "0.918", "F1-Score": "0.924", "Support": 993},
        {"Class": "BCC", "Name": "Basal cell carcinoma", "Precision": "0.873", "Recall": "0.885", "F1-Score": "0.879", "Support": 78},
        {"Class": "AKIEC", "Name": "Actinic keratosis / intraepithelial carcinoma", "Precision": "0.500", "Recall": "0.710", "F1-Score": "0.587", "Support": 31},
        {"Class": "BKL", "Name": "Benign keratosis-like lesion", "Precision": "0.775", "Recall": "0.676", "F1-Score": "0.722", "Support": 148},
        {"Class": "DF", "Name": "Dermatofibroma", "Precision": "1.000", "Recall": "0.864", "F1-Score": "0.927", "Support": 22},
        {"Class": "VASC", "Name": "Vascular lesion", "Precision": "0.941", "Recall": "0.941", "F1-Score": "0.941", "Support": 17},
    ]
    st.dataframe(cls_rows, use_container_width=True, hide_index=True)

st.markdown(
    '<div class="disclaimer"><b>Important:</b> This is a research prototype trained on HAM10000. It is not a medical device and cannot diagnose any condition. Probabilities are model scores, not clinical risk. If you are worried about a skin lesion, see a doctor.</div>',
    unsafe_allow_html=True,
)
