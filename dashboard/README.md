---
title: DualPath Mamba-ViT
emoji: 🧠
colorFrom: purple
colorTo: pink
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
short_description: One model for skin, retina and GI images, with an auto router
---

# DualPath Mamba-ViT — dashboard

Interactive demo of my MS thesis model: **one joint network that classifies skin lesions
(HAM10000), diabetic retinopathy grades (APTOS 2019) and GI endoscopy findings (Kvasir-v2)**.
Upload an image, press Analyze, a small router decides which kind of image it is (or rejects it), the matching
head of the joint model predicts, and Grad-CAM++ shows where the model looked.

![screenshot](assets/screenshot.png)

> **Research prototype, not a medical device.** Do not use it for diagnosis or treatment decisions.

## How it works

```
image ──► router (MobileNetV3, 4 classes: skin / retina / GI / other)
              │ other or low confidence ──► "image not supported"
              ▼
          DualPath Mamba-ViT
            ViT-Base patch tokens (196) ─┐
            FFT amplitude+phase → CNN ───┴► FMCA: bidirectional Mamba ∥ cross-attention → MLP
                                                  │
                                    mean-pool + CLS ► skin head (7) | retina head (5) | GI head (8)
```

| Held-out test set | Skin BAcc (%) | Retina QWK | GI BAcc (%) |
|---|---|---|---|
| Joint model (used here) | 79.94 | 0.912 | 94.62 |
| 3-fold CV, mean ± SD | 79.88 ± 1.19 | 0.898 ± 0.006 | 94.45 ± 0.29 |
| 5-fold CV, mean ± SD | 80.73 ± 1.06 | 0.894 ± 0.008 | 95.00 ± 0.34 |
| Three single-task ViT-Base | 80.61 | 0.907 | 95.38 |

The joint model has 100.9 M parameters, 60.8% fewer than three ViT-Base specialists (257.4 M).

**No GPU needed.** The original model uses the CUDA kernels of `mamba-ssm`. This app swaps in a
pure-PyTorch selective scan (`dpmv/mamba_ref.py`) with the same parameter names, so the trained
weights load unchanged. It matches mamba-ssm's reference implementation exactly, and the Kaggle
notebook checks it against the original test-set predictions. On a 2-core CPU one image takes
about 3 s with Grad-CAM++.

## Run on your computer

```bash
git clone https://github.com/<you>/dualpath-dashboard.git
cd dualpath-dashboard
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put dpmv_main_A15_fp16.pt and router.pt in weights/
python app.py                                          # http://127.0.0.1:7860
```

Without weights the app still starts in **demo mode** (random outputs, with a banner), which is
handy for working on the interface.

## Put it on Hugging Face Spaces

1. Create a **model** repo for the weights and upload both files:
   ```bash
   pip install -U huggingface_hub
   huggingface-cli login
   huggingface-cli upload <you>/dualpath-mamba-vit weights/dpmv_main_A15_fp16.pt dpmv_main_A15_fp16.pt
   huggingface-cli upload <you>/dualpath-mamba-vit weights/router.pt router.pt
   ```
2. Create a new **Space** (SDK: Gradio, hardware: CPU basic) and push this repo to it.
3. In the Space's *Settings → Variables*, add `HF_WEIGHTS_REPO = <you>/dualpath-mamba-vit`.
   (If the model repo is private, also add a secret `HF_TOKEN`.)

The YAML block at the top of this README is the Space configuration.

## Files

| Path | What it is |
|---|---|
| `app.py` | Gradio interface |
| `assets/style.css` | theme and layout |
| `dpmv/model.py` | DualPath Mamba-ViT (same layer names as training) |
| `dpmv/mamba_ref.py` | pure-PyTorch Mamba block, weight-compatible with `mamba_ssm.Mamba` |
| `dpmv/router.py` | router wrapper (temperature scaling + rejection threshold) |
| `dpmv/preprocess.py` | test-time preprocessing used in training (retina: black-border crop) |
| `dpmv/cam.py` | Grad-CAM++ on the last ViT block |
| `weights/` | model files (not in git) |

## Router

Trained on the same train/val/test splits as the main model for skin, retina and GI images, plus an
*other* class built from natural photos and other medical scans (chest X-ray, brain MRI). A
temperature fitted on validation data calibrates its probabilities, and images whose top
probability falls below a threshold (also set on validation) are rejected. It only checks the
*type* of image, not its quality.

## Datasets

HAM10000 (Tschandl et al., 2018), APTOS 2019 Blindness Detection (Kaggle), Kvasir-v2
(Pogorelov et al., 2017). Images uploaded to the app are processed in memory and not stored.
