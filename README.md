# DualPath Mamba-ViT

**One network for three screening tasks:** skin lesion classification (HAM10000, 7 classes), diabetic retinopathy grading (APTOS 2019, 5 grades) and gastrointestinal finding classification (Kvasir-v2, 8 classes).

A ViT-Base spatial path and a Fourier (amplitude + phase) frequency path produce 196 tokens each. A frequency-Mamba cross-attention (FMCA) block fuses them, with a bidirectional Mamba branch running alongside spatial-to-spectral cross-attention, and three small heads give the labels.

![architecture](figures/architecture.png)

> Code for the paper *"DualPath Mamba-ViT with Frequency-Mamba Cross-Attention for Simultaneous Tri-Domain Medical Image Diagnosis"* (Farwa Irfan, Muhammad Nouman Noor, FAST-NUCES Islamabad). Manuscript in preparation.

## Results (held-out test sets)

| Model | Parameters | Skin BAcc (%) | Retina QWK | GI BAcc (%) |
|---|---|---|---|---|
| **DualPath Mamba-ViT (joint)** | **100.87 M** | 79.94 | **0.912** | 94.62 |
| 3-fold CV, mean ± SD | | 79.88 ± 1.19 | 0.898 ± 0.006 | 94.45 ± 0.29 |
| 5-fold CV, mean ± SD | | 80.73 ± 1.06 | 0.894 ± 0.008 | 95.00 ± 0.34 |
| 3-fold ensemble | | 82.93 | 0.910 | 95.00 |
| 5-fold ensemble | | 81.90 | 0.897 | 95.75 |
| Three ViT-Base specialists | 257.41 M | 80.61 | 0.907 | 95.38 |

On these internal test sets, no significant difference from the three specialists was detected on any task (paired bootstrap and McNemar tests), with **60.8% fewer parameters**. The frequency path and Mamba fusion gave no clear test gain over a joint ViT-only model (85.82 M parameters), so most of the saving comes from sharing one backbone. All 15 ablation variants are in [`results/ablation_results.csv`](results/ablation_results.csv). Per-class precision, sensitivity, specificity and F1 are in [`results/main_per_class_metrics.csv`](results/main_per_class_metrics.csv), and the image-quality effect of contrast enhancement (PSNR, MSE, SSIM) in [`results/contrast_enhancement_psnr_ssim.csv`](results/contrast_enhancement_psnr_ssim.csv).

### External test sets (never used for training or selection)

| Test set | Images | Joint model | Specialist | Difference [95% CI] |
|---|---|---|---|---|
| BCN20000 (skin, BAcc %) | 16,284 | 46.02 | 48.99 | −2.97 [−4.31, −1.59] |
| Derm7pt (skin, BAcc %) | 959 | 70.99 | 69.17 | +1.82 [−2.40, +6.09] |
| IDRiD test (retina, QWK) | 103 | 0.602 | 0.618 | −0.016 [−0.094, +0.061] |
| GastroVision (GI, BAcc %, 3 exact Kvasir copies removed) | 2,147 | 88.29 | 87.99 | +0.30 [−1.14, +1.69] |

All models lose accuracy on external data. The joint model is significantly below the skin specialist on BCN20000 and close to the specialists on the other three sets. Summary in [`results/external_test_sets.csv`](results/external_test_sets.csv); full Derm7pt and GastroVision metrics in [`results/external_derm7pt_gastrovision_strict.csv`](results/external_derm7pt_gastrovision_strict.csv).

## Figures

| | |
|---|---|
| FMCA block ![fmca](figures/fmca.png) | Per-class confusion matrices ![confusion](figures/confusion.png) |
| Ablation study ![ablation](figures/ablation.png) | Cross-validation ![cv](figures/cross_validation.png) |


Grad-CAM++ maps on test images:

![gradcam](figures/gradcam.png)

## Repository layout

| Path | What it is |
|---|---|
| `notebooks/01_ablations_A1-A15.ipynb` | All 15 ablation variants (A1–A3 single-task baselines, fusion, Mamba, loss, preprocessing and augmentation ablations, A15 selected configuration) |
| `notebooks/02_main_model_and_cross_validation.ipynb` | Final model (A15 configuration, 50-epoch budget), 3-fold and 5-fold cross-validation, fold ensembles, efficiency report, Grad-CAM++ |
| `notebooks/03_router_and_weight_export.ipynb` | fp16 weight export (also trains the image-type router used only by the demo app; not part of the paper) |
| `notebooks/05_ablation_seeds_A16-A20.ipynb` | A16 (joint ViT-only matched to A15) and three-seed repeats of A15 and A16 (A17–A20), with the seed analysis |
| `dashboard/` | Small Gradio app for trying the model locally (not part of the paper) |
| `splits/` | Fixed Kvasir split and how the HAM10000 and APTOS splits are built |
| `results/` | Result tables used in the paper |
| `figures/` | Paper figures (PNG previews) |
| `paper_figures/` | TikZ (LaTeX) source of the schematic figures (architecture, FMCA block) |

## Reproduce

The notebooks were run on Kaggle (Tesla T4, PyTorch with `mamba-ssm`). Attach these datasets to the notebook:

- `kmader/skin-cancer-mnist-ham10000`
- `mariaherrerot/aptos2019`
- `plhalvorsen/kvasir-v2-a-gastrointestinal-tract-dataset`

Then run the notebooks in order (01 → 02 → 03). Every split uses seed 42. Long runs save a checkpoint each epoch and resume automatically when the previous output is attached as input.

## Trained weights

https://huggingface.co/farwairfan/dualpath-mamba-vit (`dpmv_main_A15_fp16.pt`, main model; `router.pt`, image-type router for the demo app)

## Datasets

HAM10000 (Tschandl et al., 2018), APTOS 2019 Blindness Detection (Kaggle), Kvasir-v2 (Pogorelov et al., 2017). External test sets: BCN20000 (Hernández-Pérez et al., 2024), Derm7pt (Kawahara et al., 2019), IDRiD (Porwal et al., 2018), GastroVision (Jha et al., 2023). The datasets are not redistributed here; download them from their original sources and follow their licences.

## Citation

```bibtex
@unpublished{irfan2026dualpath,
  author  = {Irfan, Farwa and Noor, Muhammad Nouman},
  title   = {DualPath Mamba-ViT with Frequency-Mamba Cross-Attention for Simultaneous Tri-Domain Medical Image Diagnosis},
  note    = {Manuscript in preparation},
  year    = {2026}
}
```

## Disclaimer

Research code. Not a medical device and not for diagnosis or treatment decisions.
