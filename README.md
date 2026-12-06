# DualPath Mamba-ViT

**One network for three screening tasks:** skin lesion classification (HAM10000, 7 classes), diabetic retinopathy grading (APTOS 2019, 5 grades) and gastrointestinal finding classification (Kvasir-v2, 8 classes).

A ViT-Base spatial path and a Fourier (amplitude + phase) frequency path produce 196 tokens each. A frequency-Mamba cross-attention (FMCA) block fuses them, with a bidirectional Mamba branch running alongside spatial-to-spectral cross-attention, and three small heads give the labels. An image-type router and a web dashboard show how the model can be deployed.

![architecture](figures/architecture.png)

> Code for the paper *"DualPath Mamba-ViT with Frequency-Mamba Cross-Attention for Simultaneous Tri-Domain Medical Image Diagnosis"* (Farwa Irfan, Muhammad Nouman Noor, FAST-NUCES Islamabad), submitted to *Computer Methods and Programs in Biomedicine*.

## Results (held-out test sets)

| Model | Parameters | Skin BAcc (%) | Retina QWK | GI BAcc (%) |
|---|---|---|---|---|
| **DualPath Mamba-ViT (joint)** | **100.87 M** | 79.94 | **0.912** | 94.62 |
| 3-fold CV, mean ± SD | | 79.88 ± 1.19 | 0.898 ± 0.006 | 94.45 ± 0.29 |
| 5-fold CV, mean ± SD | | 80.73 ± 1.06 | 0.894 ± 0.008 | 95.00 ± 0.34 |
| 3-fold ensemble | | 82.93 | 0.910 | 95.00 |
| 5-fold ensemble | | 81.90 | 0.897 | 95.75 |
| Three ViT-Base specialists | 257.41 M | 80.61 | 0.907 | 95.38 |

The joint model matches the three specialists (paired bootstrap and McNemar tests: no significant difference on any task) with **60.8% fewer parameters**. All 15 ablation variants are in [`results/ablation_results.csv`](results/ablation_results.csv). Per-class precision, sensitivity, specificity and F1 are in [`results/main_per_class_metrics.csv`](results/main_per_class_metrics.csv), and the image-quality effect of contrast enhancement (PSNR, MSE, SSIM) in [`results/contrast_enhancement_psnr_ssim.csv`](results/contrast_enhancement_psnr_ssim.csv).

## Figures

| | |
|---|---|
| FMCA block ![fmca](figures/fmca.png) | Router and deployment ![router](figures/router.png) |
| Ablation study ![ablation](figures/ablation.png) | Cross-validation ![cv](figures/cross_validation.png) |

![confusion](figures/confusion.png)

Grad-CAM++ maps on test images:

![gradcam](figures/gradcam.png)

Dashboard:

![dashboard](figures/dashboard.png)

## Repository layout

| Path | What it is |
|---|---|
| `notebooks/01_ablations_A1-A15.ipynb` | All 15 ablation variants (A1–A3 single-task baselines, fusion, Mamba, loss, preprocessing and augmentation ablations, A15 selected configuration) |
| `notebooks/02_main_model_and_cross_validation.ipynb` | Final model (A15 configuration, 50-epoch budget), 3-fold and 5-fold cross-validation, fold ensembles, efficiency report, Grad-CAM++ |
| `notebooks/03_router_and_weight_export.ipynb` | Image-type router (MobileNetV3-Large: skin / retina / GI / other), fp16 weight export and the CPU-vs-CUDA parity check |
| `dashboard/` | Gradio web app (runs on CPU; pure-PyTorch Mamba block with the same weights as the CUDA kernels) |
| `splits/` | Fixed Kvasir split and how the HAM10000 and APTOS splits are built |
| `results/` | Result tables used in the paper |
| `figures/` | Paper figures (PNG previews) |
| `paper_figures/` | TikZ (LaTeX) source of the schematic figures (architecture, FMCA block, router) |

## Reproduce

The notebooks were run on Kaggle (Tesla T4, PyTorch with `mamba-ssm`). Attach these datasets to the notebook:

- `kmader/skin-cancer-mnist-ham10000`
- `mariaherrerot/aptos2019`
- `plhalvorsen/kvasir-v2-a-gastrointestinal-tract-dataset`

Then run the notebooks in order (01 → 02 → 03). Every split uses seed 42. Long runs save a checkpoint each epoch and resume automatically when the previous output is attached as input.

## Dashboard

```bash
cd dashboard
pip install -r requirements.txt
# put dpmv_main_A15_fp16.pt and router.pt in dashboard/weights/
python app.py        # http://127.0.0.1:7860
```

- **Live demo:** https://huggingface.co/spaces/YOUR-HF-NAME/dualpath-mamba-vit-demo
- **Trained weights:** https://huggingface.co/YOUR-HF-NAME/dualpath-mamba-vit (`dpmv_main_A15_fp16.pt`, main model; `router.pt`, image-type router)

To run the demo yourself on Hugging Face Spaces, follow [`dashboard/README.md`](dashboard/README.md).

## Datasets

HAM10000 (Tschandl et al., 2018), APTOS 2019 Blindness Detection (Kaggle), Kvasir-v2 (Pogorelov et al., 2017). The datasets are not redistributed here; download them from their original sources and follow their licences.

## Citation

```bibtex
@article{irfan2026dualpath,
  author  = {Irfan, Farwa and Noor, Muhammad Nouman},
  title   = {DualPath Mamba-ViT with Frequency-Mamba Cross-Attention for Simultaneous Tri-Domain Medical Image Diagnosis},
  journal = {Computer Methods and Programs in Biomedicine},
  note    = {Under review},
  year    = {2026}
}
```

## Disclaimer

Research code. Not a medical device and not for diagnosis or treatment decisions.
