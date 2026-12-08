# UATM: Uncertainty-Aware Tomato Leaf Disease Classification

This repository contains the completed Kaggle experiment notebooks for **UATM** (Uncertainty-Aware Tomato Disease Classification), combining a lightweight 2D Vision State-Space (`VMambaLiteBackbone`) architecture with Evidential Deep Learning (EDL) for tomato leaf disease classification, calibration, error detection, and out-of-distribution (OOD) uncertainty estimation.

---

## Repository Structure

| Path | Description |
| --- | --- |
| `Seed_42/seed-42_Completedy.ipynb` | Full UATM model (`uatm_full_s42`) training and evaluation (seed 42) |
| `Seed_123/Seed_123_Completed.ipynb` | Full UATM model (`uatm_full_s123`) training, evaluation, and ONNX export (seed 123) |
| `Seed_2024/Seed-2024_Completed.ipynb` | Full UATM model (`uatm_full_s2024`) training and evaluation (seed 2024) |
| `Mamba+Softmax/Mamba+Softmax_Completed.ipynb` | Ablation training notebook for `mamba_softmax_s123` (Cross-Entropy + Softmax head) |
| `Mamba+Softmax/Mamba+Softmax_Eval.ipynb` | Evaluation-only notebook for `mamba_softmax_s123` (1-MSP, entropy, MC-dropout `T=20`) |
| `UATM_Mamba_EDL_Seed123_Standalone/mamba-edl_Completed .ipynb` | Ablation notebook for `mamba_edl_s123` (EDL Bayes risk loss without KL regularization) |
| `UATM_Mamba_EDL_ConstantKL_Seed123_Standalone/uatm-mamba-edl-constantkl-seed123-standalone_Completed.ipynb` | Ablation notebook for `mamba_edl_kl_s123` (EDL with constant KL weight `1.0` on all evidence) |
| `Baseline_Comparisions/UATM_Baseline_Comparisons_Kaggle_Completed.ipynb` | Conventional `timm` baselines (ResNet-50, Swin-Tiny, SwinV2-Tiny, MobileNetV3-Large, EfficientNet-B0) |

---

## Dataset and Split Protocol

All notebooks share the same PlantVillage tomato subset and deterministic perceptual-hash (pHash) grouped split (`SPLIT_SEED=123`, `PHASH_THR=6`) to prevent near-duplicate leakage across splits:

- **In-domain dataset (Tomato, 10 classes):** 18,160 images across 17,791 pHash groups:
  - **Train:** 12,713 images
  - **Validation:** 2,729 images
  - **Test:** 2,718 images
  - Verified minimum Hamming distance from `test -> train` and `val -> train`: `8` (above threshold `6`).
- **In-domain classes:**
  `Tomato___Bacterial_spot`, `Tomato___Early_blight`, `Tomato___Late_blight`, `Tomato___Leaf_Mold`, `Tomato___Septoria_leaf_spot`, `Tomato___Spider_mites Two-spotted_spider_mite`, `Tomato___Target_Spot`, `Tomato___Tomato_Yellow_Leaf_Curl_Virus`, `Tomato___Tomato_mosaic_virus`, `Tomato___healthy`.
- **OOD evaluation pool (`pv_other`):** 2,800 images across 13 non-tomato PlantVillage crop categories.

---

## Model Architecture and Training Setup

- **Backbone (`VMambaLiteBackbone`):** 4-stage hierarchical 2D selective scan (`SS2D`) architecture with channel dimensions `(64, 128, 256, 512)`, stage depths `(2, 2, 6, 2)`, and state dimension `d_state=8` (`8.61M` parameters, `4.91 GFLOPs` at `2xMACs`).
- **Evidential Head (Full UATM):** Projects features to Dirichlet concentration parameters `alpha = softplus(z) + 1.0`, predicting class probabilities `alpha / S` and epistemic uncertainty `U = K / S` where `S = sum(alpha)`.
- **Loss (`edl_full`):** Sum-of-squares Bayes risk plus annealed Dirichlet KL divergence (`KL_ANNEAL=10`) with true-class evidence masked out.
- **Optimization:** 20 epochs, learning rate `3e-4`, weight decay `0.05`, batch size `8` with gradient accumulation `4` (effective batch size `32`) for UATM variants; `timm` baselines use batch size `32` with accumulation `1`.

---

## Recorded Results

### 1. Full UATM Across Seeds (Test Set, `n=2718`)

| Run | Seed | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | ECE | Error AUROC | `pv_other` OOD AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `uatm_full_s42` | 42 | 98.86 | 98.85 | 98.68 | 98.76 | 0.1212 | 0.9529 | 0.8503 |
| `uatm_full_s123` | 123 | 98.64 | 98.22 | 98.33 | 98.27 | 0.1327 | 0.9114 | 0.8533 |
| `uatm_full_s2024` | 2024 | 98.68 | 98.54 | 98.07 | 98.30 | 0.1326 | 0.8906 | 0.8547 |

### 2. Ablation Variants (Seed 123)

| Variant | Accuracy (%) | Macro F1 (%) | ECE | Error AUROC |
| --- | --- | --- | --- | --- |
| Full model (UATM) | 98.64 | 98.27 | 0.1327 | 0.9114 |
| Mamba + Softmax | 99.48 | 99.44 | 0.0048 | 0.9826 |
| Mamba + EDL (no KL) | 99.08 | 98.94 | 0.0781 | 0.7810 |
| Mamba + EDL + KL (constant) | 99.15 | 99.07 | 0.8789 | 0.5365 |

### 3. Conventional Baselines (Seed 123)

| Model | Initialization | Params (M) | FLOPs (G, 2xMACs) | Test Acc (%) | Macro F1 (%) | ECE |
| --- | --- | --- | --- | --- | --- | --- |
| `mobilenetv3_large_100` | ImageNet pretrained | 4.21 | 0.45 | 99.93 | 99.90 | 0.0007 |
| `efficientnet_b0` | ImageNet pretrained | 4.02 | 0.80 | 99.82 | 99.80 | 0.0015 |
| `resnet50` | ImageNet pretrained | 23.53 | 8.22 | 99.74 | 99.70 | 0.0020 |
| `swin_tiny_patch4_window7_224` | ImageNet pretrained | 27.53 | 9.02 | 99.71 | 99.67 | 0.0022 |
| `swinv2_tiny_window8_256` | ImageNet pretrained | 27.59 | 11.92 | 99.63 | 99.49 | 0.0030 |
| `resnet50` | Scratch | 23.53 | 8.22 | 99.19 | 99.12 | 0.0041 |
| `swinv2_tiny_window8_256` | Scratch | 27.59 | 11.92 | 98.90 | 98.74 | 0.0023 |
| `swin_tiny_patch4_window7_224` | Scratch | 27.53 | 9.02 | 97.57 | 97.01 | 0.0061 |

---

## Running the Notebooks

1. Open the target `.ipynb` notebook in Kaggle (GPU enabled; Internet enabled if installing `timm`, `fvcore`, `onnx`, `onnxruntime`, or downloading ImageNet pretrained weights).
2. Attach the PlantVillage dataset and set `CFG["PV_ROOT"]` in Cell 2 to the mounted dataset directory.
3. Optional external OOD sets (`STUDIO_ROOT`, `MENDELEY_ROOT`) can be configured in `CFG` or left as `None`.
4. Training notebooks save resumable checkpoints (`latest.pt` / `latest.pth` and `best.pt`) under `/kaggle/working/` and export CSV tables, 300 dpi figures, and a summary ZIP archive.
