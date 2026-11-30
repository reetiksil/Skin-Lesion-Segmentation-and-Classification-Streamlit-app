# Skin Lesion Analyzer (Streamlit)

Upload a dermoscopic image -> U-Net outlines the lesion -> background turned black -> ConvNeXt-Tiny classifies it.

## 1. Model weights (`weights/`)
The two `.pth` weight files (~100 MB each) are excluded from Git and hosted in [GitHub Releases](https://github.com/reetiksil/Skin-Lesion-Segmentation-and-Classification-Streamlit-app/releases/latest).
On first run, `pipeline.py` automatically downloads any missing weight files into `weights/`.

If you are offline or using your own trained checkpoints, copy them manually into `weights/`:
| Copy this file | To this name |
|---|---|
| Segmentation notebook output `best_unet_v3_r34_50ep.pth` | `weights/seg_unet_resnet34.pth` |
| Notebook 3 output `results/convnext_tiny/best_ema.pth` | `weights/cls_convnext_tiny.pth` |

## 2. Check three constants in `pipeline.py` (the block marked MUST MATCH TRAINING)
* `CACHE_SIZE`: the `CLS_SIZE` you used in notebook 2, cell A1 (320 if you re-cached at 320, otherwise 224).
* `CLS_SIZE`: the "training size" printed by notebook 3, cell B1 (`Cached images: ...px | training size: ...px`).
* `SEG_SIZE` (320) and `SEG_THR` (0.70) come from your segmentation notebook.

## 3. Match library versions (recommended)
In a Kaggle cell run:
    import torch, timm, segmentation_models_pytorch as smp
    print(torch.__version__, timm.__version__, smp.__version__)
and pin those versions in `requirements.txt`. Differences in `segmentation-models-pytorch` can change layer names
and make the weights fail to load.

## 4. Run
    pip install -r requirements.txt
    streamlit run app.py

## Deploying
* Model weights (~100 MB each) are stored in GitHub Releases and auto-downloaded on startup if not present in `weights/`. You can override the base download URL with the `WEIGHTS_BASE_URL` environment variable if needed.
* Hugging Face Spaces (Streamlit or Docker, free CPU) has far more memory than Streamlit Community Cloud and is the safer choice.
* Not a medical device. Do not present results as a diagnosis.
