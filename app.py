"""Streamlit front end: upload a dermoscopic image -> segmentation -> lesion isolation -> classification."""
import io

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="Skin Lesion Analyzer", page_icon="🩺", layout="wide")

# ------------------------------------------------------------------------------------------------
# Class information
# ------------------------------------------------------------------------------------------------
INFO = {
    "MEL":   dict(name="Melanoma",                               group="malignant", note="A serious form of skin cancer that develops from pigment cells."),
    "NV":    dict(name="Melanocytic nevus",                      group="benign",    note="A common benign mole made of pigment cells."),
    "BCC":   dict(name="Basal cell carcinoma",                   group="malignant", note="The most common skin cancer; slow growing and rarely spreads."),
    "AKIEC": dict(name="Actinic keratosis / intraepithelial carcinoma", group="malignant", note="A sun-damage lesion that can be pre-cancerous."),
    "BKL":   dict(name="Benign keratosis-like lesion",           group="benign",    note="Includes seborrheic keratosis and similar benign growths."),
    "DF":    dict(name="Dermatofibroma",                         group="benign",    note="A harmless firm skin nodule."),
    "VASC":  dict(name="Vascular lesion",                        group="benign",    note="Lesions of blood vessels, such as angiomas."),
}
MALIGNANT = [k for k, v in INFO.items() if v["group"] == "malignant"]
CONCERN_LEVEL = 0.25      # combined probability of MEL+BCC+AKIEC above which a caution is shown (UX heuristic, not clinical)
LOW_CONFIDENCE = 0.50

# ------------------------------------------------------------------------------------------------
# Styling
# ------------------------------------------------------------------------------------------------
st.markdown(
    """
<style>
:root{
  --ink:#16202a; --muted:#5b6b7b; --line:#e3e9ef; --card:#ffffff; --bg:#f4f7fa;
  --teal:#0f766e; --teal-soft:#d9f2ee; --amber:#b45309; --amber-soft:#fdf0d9;
  --red:#b42318; --red-soft:#fde4e1; --green:#166534; --green-soft:#dff4e5;
}
.block-container{padding-top:1.6rem; padding-bottom:3rem; max-width:1250px;}
html, body, [class*="css"]{font-family: Inter, "Segoe UI", system-ui, -apple-system, sans-serif;}
#MainMenu, footer{visibility:hidden;}

.hero{
  background: linear-gradient(120deg,#0b3b44 0%,#0f766e 55%,#1aa395 100%);
  border-radius:20px; padding:34px 38px; color:#fff; margin-bottom:22px;
  box-shadow:0 10px 30px rgba(15,118,110,.22);
}
.hero h1{margin:0 0 6px 0; font-size:2.05rem; font-weight:750; letter-spacing:-.02em; color:#fff;}
.hero p{margin:0; font-size:1.02rem; color:#d8f3ef; max-width:760px; line-height:1.55;}
.chips{margin-top:16px; display:flex; gap:8px; flex-wrap:wrap;}
.chip{background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.28); color:#fff;
      padding:5px 12px; border-radius:999px; font-size:.8rem; font-weight:600;}

.card{background:var(--card); border:1px solid var(--line); border-radius:16px; padding:20px 22px;
      box-shadow:0 1px 2px rgba(16,24,40,.04);}
.step-title{display:flex; align-items:center; gap:10px; font-weight:700; color:var(--ink); margin:6px 0 8px 0;}
.step-num{width:26px; height:26px; border-radius:50%; background:var(--teal); color:#fff; font-size:.8rem;
          display:inline-flex; align-items:center; justify-content:center; font-weight:700;}
.step-sub{color:var(--muted); font-size:.85rem; margin:-4px 0 10px 36px;}

.how{display:grid; grid-template-columns:repeat(3,1fr); gap:16px; margin-top:8px;}
.how .card h4{margin:10px 0 4px 0; color:var(--ink); font-size:1.02rem;}
.how .card p{margin:0; color:var(--muted); font-size:.9rem; line-height:1.5;}
.how .ico{font-size:1.6rem;}
@media (max-width: 800px){ .how{grid-template-columns:1fr;} }

.pred-label{color:var(--muted); font-size:.78rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase;}
.pred-code{font-size:2.6rem; font-weight:800; letter-spacing:-.03em; color:var(--ink); line-height:1.1; margin-top:2px;}
.pred-name{font-size:1.1rem; font-weight:600; color:var(--ink); margin-top:2px;}
.pred-note{color:var(--muted); font-size:.9rem; margin-top:10px; line-height:1.5;}
.pill{display:inline-block; padding:4px 12px; border-radius:999px; font-size:.78rem; font-weight:700; margin-top:12px;}
.pill.malignant{background:var(--red-soft); color:var(--red);}
.pill.benign{background:var(--green-soft); color:var(--green);}
.conf{margin-top:16px; font-size:.82rem; color:var(--muted); font-weight:600;}
.conf b{color:var(--ink); font-size:1.5rem; font-weight:800; margin-left:6px;}

.bars{display:flex; flex-direction:column; gap:11px; margin-top:6px;}
.row{display:grid; grid-template-columns:190px 1fr 62px; gap:12px; align-items:center;}
.lab{font-weight:700; color:var(--ink); font-size:.92rem; line-height:1.2;}
.lab span{display:block; font-weight:500; color:var(--muted); font-size:.74rem; margin-top:1px;}
.track{background:#edf1f5; border-radius:999px; height:12px; overflow:hidden;}
.bar{height:100%; border-radius:999px; background:#9fb3c8;}
.bar.top{background:linear-gradient(90deg,#0f766e,#1aa395);}
.val{text-align:right; font-weight:700; font-variant-numeric:tabular-nums; color:var(--ink); font-size:.92rem;}
@media (max-width: 640px){ .row{grid-template-columns:110px 1fr 54px;} .lab span{display:none;} }

.notice{border-radius:12px; padding:12px 16px; font-size:.9rem; line-height:1.5; margin-top:12px; border:1px solid;}
.notice.warn{background:var(--amber-soft); border-color:#f0d39a; color:#7a3b05;}
.notice.alert{background:var(--red-soft); border-color:#f3b8b2; color:#7a1a12;}
.notice.info{background:var(--teal-soft); border-color:#b5e3dc; color:#0b4f49;}
.disclaimer{margin-top:26px; padding:14px 18px; border-radius:12px; background:#eef2f6; color:#44525f; font-size:.84rem; line-height:1.55;}

section[data-testid="stSidebar"]{background:#ffffff; border-right:1px solid var(--line);}
.side-h{font-weight:700; color:var(--ink); margin:4px 0 6px 0;}
.metric{display:flex; justify-content:space-between; padding:6px 0; border-bottom:1px dashed var(--line); font-size:.88rem; color:var(--muted);}
.metric b{color:var(--ink);}
[data-testid="stFileUploader"] section{border:2px dashed #b9c7d4; border-radius:16px; background:#fff; padding:26px;}
[data-testid="stFileUploader"] section:hover{border-color:var(--teal);}
div[data-testid="stImage"] img{border-radius:12px;}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------------------------
# Model loading and analysis (cached)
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


def bars_html(probs: dict, top: str) -> str:
    rows = []
    for k, v in sorted(probs.items(), key=lambda kv: -kv[1]):
        cls = "bar top" if k == top else "bar"
        rows.append(
            f'<div class="row"><div class="lab">{k}<span>{INFO[k]["name"]}</span></div>'
            f'<div class="track"><div class="{cls}" style="width:{max(v * 100, 0.6):.1f}%"></div></div>'
            f'<div class="val">{v * 100:.1f}%</div></div>'
        )
    return '<div class="bars">' + "".join(rows) + "</div>"


# ------------------------------------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-h">Settings</div>', unsafe_allow_html=True)
    tta = st.toggle("High-accuracy mode", value=True,
                    help="Analyzes four flipped copies of the image and averages them. Slightly more accurate, about 4x slower.")
    show_details = st.toggle("Show technical details", value=False)
    st.markdown("---")
    st.markdown('<div class="side-h">About the model</div>', unsafe_allow_html=True)
    st.markdown(
        """
<div style="color:#5b6b7b;font-size:.88rem;line-height:1.55;margin-bottom:8px">
A U-Net (ResNet-34) outlines the lesion. Everything outside it is turned black, and a ConvNeXt-Tiny
classifier looks only at the lesion. Trained on HAM10000 (7 classes).
</div>
<div class="metric"><span>Test macro-F1</span><b>0.81</b></div>
<div class="metric"><span>Test accuracy</span><b>86%</b></div>
<div class="metric"><span>Melanoma recall</span><b>72%</b></div>
<div class="metric"><span>Test split</span><b>by lesion</b></div>
<div style="color:#5b6b7b;font-size:.78rem;margin-top:10px;line-height:1.5">
Measured on held-out images from one dataset. Melanoma recall of 72% means about 1 in 4 melanomas in the test set
was missed. Photos from other cameras or clinics can perform worse.
</div>
""",
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------------------------------------
# Header
# ------------------------------------------------------------------------------------------------
st.markdown(
    """
<div class="hero">
  <h1>Skin Lesion Analyzer</h1>
  <p>Upload a dermoscopic image. The app outlines the lesion, removes the surrounding skin,
  and classifies only the lesion into one of seven diagnostic categories.</p>
  <div class="chips">
    <span class="chip">Segmentation: U-Net</span>
    <span class="chip">Classification: ConvNeXt-Tiny</span>
    <span class="chip">Research prototype, not a medical device</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

up = st.file_uploader("Upload a dermoscopic image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

# ------------------------------------------------------------------------------------------------
# Empty state
# ------------------------------------------------------------------------------------------------
if up is None:
    st.markdown(
        """
<div class="how">
  <div class="card"><div class="ico">🖼️</div><h4>1. Upload</h4>
    <p>Drop in a dermoscopic photo (JPG or PNG). Works best with a single lesion near the center of the frame.</p></div>
  <div class="card"><div class="ico">✂️</div><h4>2. Isolate the lesion</h4>
    <p>A segmentation network draws the lesion outline, and the healthy skin is blacked out so it can't influence the result.</p></div>
  <div class="card"><div class="ico">🔬</div><h4>3. Classify</h4>
    <p>A second network looks only at the lesion and gives a probability for each of the seven categories.</p></div>
</div>
<div class="disclaimer"><b>Important:</b> this is a research prototype. It is not a medical device and cannot diagnose
any condition. Do not use it to make decisions about your health. If you are worried about a skin lesion, see a doctor.</div>
""",
        unsafe_allow_html=True,
    )
    st.stop()

# ------------------------------------------------------------------------------------------------
# Analysis
# ------------------------------------------------------------------------------------------------
file_bytes = up.getvalue()
try:
    with st.status("Analyzing image...", expanded=False) as status:
        status.update(label="Loading models (first run only)...")
        get_models()
        status.update(label="Outlining the lesion and classifying...")
        res = analyze(file_bytes, tta)
        status.update(label="Done", state="complete")
except FileNotFoundError as e:
    st.error(f"A model file is missing: {e.filename}. Copy the two .pth files into the `weights/` folder (see README).")
    st.stop()
except Exception as e:      # noqa: BLE001
    st.error(f"Something went wrong while analyzing this image: {e}")
    st.stop()

probs = res["probs"]
top = max(probs, key=probs.get)
conf = probs[top]
concern = sum(probs[k] for k in MALIGNANT)

# --- Step 1-3: the pipeline, visualized
st.markdown("### How the image was processed")
c1, c2, c3 = st.columns(3, gap="large")
with c1:
    st.markdown('<div class="step-title"><span class="step-num">1</span>Your image</div>'
                '<div class="step-sub">Detected lesion outlined in teal</div>', unsafe_allow_html=True)
    st.image(res["overlay"], use_container_width=True)
with c2:
    st.markdown('<div class="step-title"><span class="step-num">2</span>Predicted mask</div>'
                '<div class="step-sub">White = lesion, black = skin</div>', unsafe_allow_html=True)
    st.image(res["mask"], use_container_width=True, clamp=True)
with c3:
    st.markdown('<div class="step-title"><span class="step-num">3</span>Seen by the classifier</div>'
                '<div class="step-sub">Lesion only, background removed</div>', unsafe_allow_html=True)
    st.image(res["crop"], use_container_width=True)

# --- Result
st.markdown("### Result")
left, right = st.columns([5, 7], gap="large")
with left:
    info = INFO[top]
    group_txt = "Typically malignant or pre-malignant class" if info["group"] == "malignant" else "Typically benign class"
    st.markdown(
        f"""
<div class="card">
  <div class="pred-label">Most likely category</div>
  <div class="pred-code">{top}</div>
  <div class="pred-name">{info["name"]}</div>
  <span class="pill {info["group"]}">{group_txt}</span>
  <div class="pred-note">{info["note"]}</div>
  <div class="conf">Model confidence<b>{conf * 100:.0f}%</b></div>
</div>
""",
        unsafe_allow_html=True,
    )
with right:
    st.markdown(f'<div class="card"><div class="pred-label" style="margin-bottom:10px">Probability for each category</div>'
                f'{bars_html(probs, top)}</div>', unsafe_allow_html=True)

# --- Notices
notices = []
if res["fallback"]:
    notices.append(("warn", "No clear lesion was found, so the whole image was analyzed instead of a lesion outline. "
                            "Treat this result as unreliable."))
if conf < LOW_CONFIDENCE:
    notices.append(("warn", f"The model is not confident (top category {conf * 100:.0f}%). Several categories are plausible."))
if info["group"] == "benign" and concern >= CONCERN_LEVEL:
    notices.append(("alert", f"Although the top category is benign, the combined probability of melanoma, basal cell carcinoma "
                             f"and actinic keratosis is {concern * 100:.0f}%. Please have this lesion looked at by a clinician."))
if info["group"] == "malignant":
    notices.append(("alert", "The top category is a malignant or pre-malignant type. Please have this lesion examined by a clinician. "
                             "This tool cannot confirm a diagnosis."))
for kind, text in notices:
    st.markdown(f'<div class="notice {kind}">{text}</div>', unsafe_allow_html=True)

# --- Downloads
st.markdown("&nbsp;")
d1, d2, d3, _ = st.columns([2, 2, 2, 4])
d1.download_button("Download mask (PNG)", png_bytes(res["mask"]), "lesion_mask.png", "image/png", use_container_width=True)
d2.download_button("Download isolated lesion (PNG)", png_bytes(res["crop"]), "lesion_isolated.png", "image/png", use_container_width=True)
csv = "category,name,probability\n" + "\n".join(f"{k},{INFO[k]['name']},{v:.5f}" for k, v in sorted(probs.items(), key=lambda kv: -kv[1]))
d3.download_button("Download probabilities (CSV)", csv, "probabilities.csv", "text/csv", use_container_width=True)

# --- Technical details
if show_details:
    with st.expander("Technical details", expanded=True):
        thr = "whole image (no lesion found)" if res["threshold"] is None else f'{res["threshold"]:.2f}'
        st.markdown(
            f"""
- **Segmentation threshold used:** {thr}
- **Lesion area:** {res["area_frac"] * 100:.1f}% of the image
- **Processed image size:** {res["image"].shape[1]} x {res["image"].shape[0]} px
- **Time:** segmentation {res["seconds_seg"]:.2f} s, classification {res["seconds_cls"]:.2f} s on `{res["device"]}`
- **High-accuracy mode:** {"on (4 views)" if tta else "off"}
"""
        )

st.markdown(
    '<div class="disclaimer"><b>Important:</b> this is a research prototype trained on a public dataset. It is not a medical device '
    'and cannot diagnose any condition. Probabilities are model scores, not clinical risk. If you are worried about a skin lesion, '
    'see a doctor.</div>',
    unsafe_allow_html=True,
)
