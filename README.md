# Image Classification on Caltech-101
### Comparing Classical ML, CNNs, and Vision Transformers

**Junyi (Conny) Zhou** · Harvard University

---

## Overview

This project benchmarks three image classification approaches on the
[Caltech-101](https://data.caltech.edu/records/mzrjq-6wc02) dataset
(8,677 images, 101 categories):

| Model | Val Top-1 | Test Top-1 | Test Top-5 | Train Time |
|---|---|---|---|---|
| HOG + Random Forest | 0.488 | 0.507 | 0.674 | 876 s (CPU) |
| ResNet-18 (fine-tuned) | 0.950 | 0.953 | 0.995 | 508 s (T4 GPU) |
| **ViT-B/16 (fine-tuned)** | **0.969** | **0.972** | **0.998** | **4,737 s (T4 GPU)** |

Ablation studies on ResNet-18 show that minimal augmentation and SGD
outperform heavier regularisation and adaptive optimizers in this fine-tuning setting.

---

## Repository Structure

```
mini1/
├── data/
│   ├── 01_data_preparation.ipynb        # download, split, visualize dataset
│   ├── 02_model_classical_ml.ipynb      # HOG + Random Forest pipeline
│   ├── 03_model_deep_learning.ipynb     # ResNet-18 and ViT-B/16 fine-tuning
│   ├── 04_ablation_studies.ipynb        # augmentation and optimizer ablations
│   └── 05_evaluation_and_report_plots.ipynb  # final tables and figures
├── plots/                               # all figures used in the report
└── report/
    ├── main.tex                         # ACL-format LaTeX report
    └── references.bib
```

---

## Reproducing the Results

All notebooks are designed to run on **Google Colab** with a free T4 GPU.
Open each notebook in order and run all cells.

**Prerequisites** (handled automatically inside each notebook):
- Google Drive mounted at `/content/drive/MyDrive/mini1/`
- Caltech-101 dataset downloaded via Kaggle API

**Recommended run order:**
1. `01_data_preparation` — creates `splits.csv` on Drive
2. `02_model_classical_ml` — trains HOG + RF, saves results to Drive
3. `03_model_deep_learning` — fine-tunes ResNet-18 and ViT-B/16, saves checkpoints
4. `04_ablation_studies` — runs augmentation and optimizer ablations
5. `05_evaluation_and_report_plots` — generates all plots for the report

---

## Key Findings

- **Transfer learning is decisive**: both ResNet-18 and ViT-B/16 improve over HOG+RF by ~45 percentage points simply by leveraging ImageNet pretraining.
- **ViT outperforms ResNet-18** by 1.8 pp (97.2% vs 95.3% Top-1) at ~9× the training cost.
- **Less augmentation is better** on Caltech-101: heavy augmentation destroys colour/orientation cues that are category-diagnostic (e.g., *flamingo*, *stop_sign*).
- **SGD beats Adam/AdamW** for fine-tuning on small datasets, consistent with SGD finding flatter, more generalizable minima.

---

## Report

The full write-up is in `report/main.tex` (ACL 2023 format).
To compile: upload the `report/` folder and `plots/` folder to Overleaf and set `main.tex` as the main document.
