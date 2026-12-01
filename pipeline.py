"""
Inference pipeline: upload -> segmentation -> black-background lesion crop -> classification.

The preprocessing below mirrors the training notebooks exactly (notebook 2 cells A3-A7 and
notebook 3 cells B1-B3). If you change any constant in the "MUST MATCH TRAINING" block,
the classifier will silently get inputs it was never trained on.
"""
from __future__ import annotations

import os
import shutil
import urllib.request

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import timm
import torch
from scipy import ndimage as ndi

# ----------------------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(BASE, "weights")
SEG_WEIGHTS = os.path.join(WEIGHTS_DIR, "seg_unet_resnet34.pth")     # from segmentation notebook
CLS_WEIGHTS = os.path.join(WEIGHTS_DIR, "cls_convnext_tiny.pth")     # results/convnext_tiny/best_ema.pth
CLS_BACKBONE = "convnext_tiny"
RELEASE_BASE_URL = os.environ.get(
    "WEIGHTS_BASE_URL",
    "https://github.com/reetiksil/Skin-Lesion-Segmentation-and-Classification-Streamlit-app/releases/latest/download",
).rstrip("/")

# ----------------------------------------------------------------------------------------
# MUST MATCH TRAINING
# ----------------------------------------------------------------------------------------
CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
SEG_SIZE = 320                    # segmentation input size (notebook 1, IMG_SIZE)
SEG_THR = 0.70                    # tuned threshold (notebook 1, cell 19)
RETRY_THRS = (0.5, 0.3, 0.15)     # retry thresholds for tiny lesions (notebook 2, cell A7)
CACHE_SIZE = 320                  # size of the saved crops = CLS_SIZE in notebook 2, cell A1
CLS_SIZE = 288                    # classifier input size = "training size" printed by notebook 3, cell B1
# ----------------------------------------------------------------------------------------

MAX_SIDE = 1280                   # very large uploads are shrunk first (speed / memory)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------
def _ensure_weight(path: str) -> None:
    """Download a model weight file from GitHub Releases if not present locally."""
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    name = os.path.basename(path)
    url = f"{RELEASE_BASE_URL}/{name}"
    tmp_path = f"{path}.tmp"
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, open(tmp_path, "wb") as out:
            shutil.copyfileobj(resp, out)
        os.replace(tmp_path, path)
    except Exception as exc:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise RuntimeError(
            f"Missing weight file '{path}' and failed to download it from '{url}'. "
            "Download it manually from the GitHub Release and place it in weights/."
        ) from exc


def load_models():
    _ensure_weight(SEG_WEIGHTS)
    _ensure_weight(CLS_WEIGHTS)
    seg = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1,
                   activation=None, decoder_attention_type="scse")
    seg.load_state_dict(torch.load(SEG_WEIGHTS, map_location="cpu"))
    cls = timm.create_model(CLS_BACKBONE, pretrained=False, num_classes=len(CLASSES))
    cls.load_state_dict(torch.load(CLS_WEIGHTS, map_location="cpu"))
    return seg.to(DEVICE).eval(), cls.to(DEVICE).eval()


# ----------------------------------------------------------------------------------------
# Image helpers (pure numpy / OpenCV)
# ----------------------------------------------------------------------------------------
def limit_size(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)


def dull_razor(img_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove dark dermoscopic hairs via black-hat morphology and Telea inpainting."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (17, 17))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, hair_mask = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    cleaned = cv2.inpaint(img_rgb, hair_mask, 1, cv2.INPAINT_TELEA)
    return cleaned, hair_mask


def clean_mask(m: np.ndarray) -> np.ndarray:
    """Keep only the largest blob and fill its holes."""
    m = m.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return ndi.binary_fill_holes(lab == k).astype(np.uint8)


def square_crop(img: np.ndarray, mask: np.ndarray, margin: float = 0.10) -> np.ndarray:
    """Square box around the mask with a 10% margin; pads with black outside the image."""
    ys, xs = np.where(mask > 0)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = int(max(y1 - y0, x1 - x0) * (1 + 2 * margin))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    top, left, pad = cy - side // 2, cx - side // 2, side
    p = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    return p[top + pad: top + pad + side, left + pad: left + pad + side]


def make_mask(prob: np.ndarray):
    """Probability map -> final lesion mask. Returns (mask, threshold_used, fallback_flag)."""
    h, w = prob.shape
    m = clean_mask(prob > SEG_THR)
    used, fallback = SEG_THR, False
    if m.mean() < 0.01:                                   # tiny or missing lesion: retry with lower thresholds
        for thr in RETRY_THRS:
            cand = clean_mask(prob > thr)
            if cand.mean() >= 0.001:
                m, used = cand, thr
                break
        else:                                             # nothing found: use the whole image
            m, used, fallback = np.ones((h, w), np.uint8), None, True
    k = 2 * max(1, int(0.01 * min(h, w))) + 1             # keep a thin rim of border skin
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return m, used, fallback


def isolate_lesion(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Black background + square crop, resized exactly like the training images."""
    crop = square_crop(img * mask[..., None], mask)
    crop = cv2.resize(crop, (CACHE_SIZE, CACHE_SIZE), interpolation=cv2.INTER_AREA)
    if CACHE_SIZE != CLS_SIZE:
        crop = cv2.resize(crop, (CLS_SIZE, CLS_SIZE), interpolation=cv2.INTER_AREA)
    return crop


def outline_overlay(img: np.ndarray, mask: np.ndarray, fallback: bool,
                    color=(20, 220, 190)) -> np.ndarray:
    ov = img.copy()
    if fallback:
        return ov
    tint = (0.82 * ov.astype(np.float32) + 0.18 * np.array(color, np.float32)).astype(np.uint8)
    ov[mask > 0] = tint[mask > 0]
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    th = max(2, int(round(0.005 * max(img.shape[:2]))))
    cv2.drawContours(ov, cnts, -1, color, th, lineType=cv2.LINE_AA)
    return ov


# ----------------------------------------------------------------------------------------
# Neural network steps
# ----------------------------------------------------------------------------------------
def _to_tensor(img_rgb_u8: np.ndarray) -> torch.Tensor:
    x = (img_rgb_u8.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0).to(DEVICE)


def _views(x: torch.Tensor, tta: bool):
    return (x, x.flip(-1), x.flip(-2), x.flip(-1, -2)) if tta else (x,)


@torch.no_grad()
def segment_probs(seg, img: np.ndarray, tta: bool = True) -> np.ndarray:
    h, w = img.shape[:2]
    x = _to_tensor(cv2.resize(img, (SEG_SIZE, SEG_SIZE), interpolation=cv2.INTER_AREA))
    views = _views(x, tta)
    outs = [torch.sigmoid(seg(views[0]).float())]
    if tta:
        outs += [torch.sigmoid(seg(views[1]).float()).flip(-1),
                 torch.sigmoid(seg(views[2]).float()).flip(-2),
                 torch.sigmoid(seg(views[3]).float()).flip(-1, -2)]
    p = (sum(outs) / len(outs))[0, 0].cpu().numpy()
    return cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)


@torch.no_grad()
def classify(cls, crop: np.ndarray, tta: bool = True) -> np.ndarray:
    x = _to_tensor(crop)
    p = sum(cls(v).float().softmax(1) for v in _views(x, tta)) / (4 if tta else 1)
    return p[0].cpu().numpy()


# ----------------------------------------------------------------------------------------
# Full pipeline
# ----------------------------------------------------------------------------------------
def run_pipeline(seg, cls, img_rgb: np.ndarray, tta: bool = True, use_dull_razor: bool = False) -> dict:
    import time
    raw = limit_size(np.ascontiguousarray(img_rgb))

    t_hair0 = time.perf_counter()
    if use_dull_razor:
        img, hair_mask = dull_razor(raw)
        hair_frac = float((hair_mask > 0).mean())
    else:
        img, hair_mask, hair_frac = raw, None, 0.0
    t_hair1 = time.perf_counter()

    t0 = time.perf_counter()
    prob = segment_probs(seg, img, tta)
    mask, thr, fallback = make_mask(prob)
    t1 = time.perf_counter()

    crop = isolate_lesion(img, mask)
    probs = classify(cls, crop, tta)
    t2 = time.perf_counter()

    return dict(
        raw_image=raw,
        image=img,
        hair_mask=hair_mask,
        hair_frac=hair_frac,
        used_dull_razor=use_dull_razor,
        mask=(mask * 255).astype(np.uint8),
        overlay=outline_overlay(img, mask, fallback),
        crop=crop,
        probs={c: float(p) for c, p in zip(CLASSES, probs)},
        fallback=fallback,
        threshold=thr,
        area_frac=float(mask.mean()),
        seconds_hair=t_hair1 - t_hair0,
        seconds_seg=t1 - t0,
        seconds_cls=t2 - t1,
        device=str(DEVICE),
    )
