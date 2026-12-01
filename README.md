# Skin Lesion Segmentation & Classification (Streamlit)

A two-stage dermoscopic image analysis web app built with PyTorch and Streamlit.  
Upload a dermoscopic image and the app:
1. **Segments** the lesion using a **U-Net (ResNet-34 + scSE)** model.
2. **Isolates** the lesion on a black background (keeping only the largest connected component with holes filled) so surrounding skin artifacts do not bias classification.
3. **Classifies** the isolated lesion crop using **ConvNeXt-Tiny** across the 7 **HAM10000** diagnostic categories.

> **Disclaimer:** This project is a research prototype trained on a public dataset. It is **not** a medical device and cannot diagnose any condition.

---

## Features
- **Interactive Diagnostic Dashboard:** Top-level KPI strip (primary prediction, confidence & runner-up margin, combined malignant-group score `MEL + BCC + AKIEC`, segmented lesion area, and runtime) with prominent clinical caution banners.
- **Optional Dull Razor Hair Removal:** Sidebar toggle applying 17×17 cross black-hat morphology + Telea inpainting prior to segmentation (off by default to match training; useful when heavy dark hairs occlude the lesion).
- **Tabbed Workspace:**
  - **Diagnostic Summary:** Primary diagnosis card with malignant-group risk gauge, segmented/crop confirmation previews, and color-coded 7-class differential distribution.
  - **Segmentation & Preprocessing:** Stage-by-stage visual inspection (including detected hair mask and inpainted image when Dull Razor is enabled) plus inference telemetry.
  - **Validation & Benchmarks:** Held-out segmentation and per-class HAM10000 test benchmark tables.
  - **Exports & Class Guide:** Downloads for lesion overlay (`PNG`), binary mask (`PNG`), isolated crop (`PNG`), probabilities (`CSV`), diagnostic report (`JSON`), and optional Dull Razor artifacts, alongside the HAM10000 class reference.
- **4x Test-Time Augmentation (TTA):** Optional sidebar toggle averaging predictions across 4 flipped views.
- **Automatic Weight Fetching:** Missing `.pth` checkpoints are automatically downloaded from [GitHub Releases](https://github.com/reetiksil/Skin-Lesion-Segmentation-and-Classification-Streamlit-app/releases/latest) on first startup.

---

## Quick Start

```bash
git clone https://github.com/reetiksil/Skin-Lesion-Segmentation-and-Classification-Streamlit-app.git
cd Skin-Lesion-Segmentation-and-Classification-Streamlit-app
pip install -r requirements.txt
streamlit run app.py
```

On first run, `pipeline.py` automatically downloads `seg_unet_resnet34.pth` and `cls_convnext_tiny.pth` into `weights/`.

### Manual / Offline Weight Setup
If you are offline or testing custom checkpoints, place the two files in `weights/`:

| Source checkpoint | Target path |
|---|---|
| Segmentation notebook output (`best_unet_v3_r34_50ep.pth`) | `weights/seg_unet_resnet34.pth` |
| Classifier notebook output (`results/convnext_tiny/best_ema.pth`) | `weights/cls_convnext_tiny.pth` |

You can also override the release download base URL via the `WEIGHTS_BASE_URL` environment variable.

---

## Project Structure

```text
.
├── app.py                  # Streamlit UI (KPIs, tabbed workspace, exports, notices)
├── pipeline.py             # Model loading, auto-download, segmentation & classification pipeline
├── requirements.txt        # Python dependencies (configured for CPU PyTorch wheels)
├── .streamlit/config.toml  # Light theme & 20 MB upload limit
└── weights/                # Model checkpoints (.pth files gitignored, auto-downloaded on startup)
```

---

## HAM10000 Classes

| Code | Category | Group |
|---|---|---|
| `MEL` | Melanoma | Malignant / Pre-malignant |
| `BCC` | Basal cell carcinoma | Malignant / Pre-malignant |
| `AKIEC` | Actinic keratosis / intraepithelial carcinoma | Malignant / Pre-malignant |
| `NV` | Melanocytic nevus | Benign |
| `BKL` | Benign keratosis-like lesion | Benign |
| `DF` | Dermatofibroma | Benign |
| `VASC` | Vascular lesion | Benign |

---

## Model Benchmarks & Training Alignment

### Stage 1 — Segmentation (U-Net ResNet-34 + scSE, 50 epochs, Focal Tversky + BCE)
- **Peak Validation Dice (batch-pooled, `thr = 0.50`):** `95.14%`

| Held-out Test Setting | Dice (batch-pooled) | Dice (per-image) | IoU (per-image) |
|---|---|---|---|
| Plain, `thr = 0.50` | 95.09% | 95.16% | 91.28% |
| Flip-TTA, `thr = 0.50` | 95.25% | 95.30% | 91.51% |
| **Flip-TTA, `thr = 0.70` (app default)** | **95.45%** | **95.54%** | **91.90%** |

### Stage 2 — Classification (ConvNeXt-Tiny EMA on HAM10000, `n = 1,476` lesion-grouped test split, 4x TTA)
- **Val macro-F1 (4x TTA):** `0.812` *(epoch 13 plain: `0.821`)* | **Test accuracy:** `86.2%` | **Test macro-F1:** `0.809` | **Balanced accuracy:** `81.6%` | **Weighted F1:** `0.864` | **Melanoma recall:** `71.7%`

If you retrain the models, keep the `MUST MATCH TRAINING` block in `pipeline.py` aligned with your training notebooks:
- `SEG_SIZE = 320`, `SEG_THR = 0.70`, `RETRY_THRS = (0.5, 0.3, 0.15)`
- `CACHE_SIZE = 320` (crop size saved during preprocessing)
- `CLS_SIZE = 288` (classifier input resolution)

### Library Version Tip
Differences in `segmentation-models-pytorch` or `timm` versions can change state-dict layer names. If you encounter weight-loading errors with custom checkpoints, check your training environment versions:

```python
import torch, timm, segmentation_models_pytorch as smp
print(torch.__version__, timm.__version__, smp.__version__)
```
and pin them in `requirements.txt`.

---

## Deploying
- **Hugging Face Spaces** (Streamlit or Docker, free CPU tier) provides more memory than Streamlit Community Cloud and is the recommended hosting option for PyTorch + U-Net + ConvNeXt-Tiny.
- `requirements.txt` uses `--extra-index-url https://download.pytorch.org/whl/cpu` to keep container images lightweight on CPU hosts.
