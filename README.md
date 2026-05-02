# T2D Mortality Prediction: Systematic Review & Comparative ML Study

## Overview

This project combines a **systematic review of 38 studies** (2022-2026) with an **original comparative study** evaluating 7 machine learning models for predicting all-cause mortality in Type 2 Diabetes patients using the NHANES cohort (N=7,507).

The central research question: **Can Mamba State Space Models compete with tree-based ensembles on cross-sectional clinical tabular data?**

**Key Finding:** XGBoost achieved AUC=0.942, while Mamba SSM reached only AUC=0.770. Tree-based ensembles remain superior for static tabular clinical data. Mamba requires longitudinal temporal structure to leverage its sequential inductive bias.

---

## Project Structure

```
t2d_project/
├── README.md                           # This file
├── data/
│   ├── README.md                       # Dataset documentation
│   ├── type2_dataset_final_clean.csv   # NHANES T2D cohort (7,507 x 57)
│   └── evidence_extraction.csv         # Systematic review data (38 studies x 60+ cols)
├── models/
│   ├── README.md                       # Model documentation
│   ├── src/
│   │   ├── mamba_pytorch.py            # Mamba SSM architecture (MambaBlock + MambaTabularPure)
│   │   └── complete_pipeline.py        # Full 7-model pipeline with SHAP, fairness, calibration
│   ├── results/                        # Generated: CSVs, model card, saved models
│   └── figures/                        # Generated: ROC, SHAP, confusion matrices, etc.
├── paper/
│   ├── README.md                       # Paper compilation guide
│   ├── manuscript.tex                  # Full LaTeX manuscript (~2,200 lines)
│   ├── references.bib                  # 67 BibTeX entries
│   ├── generate_all_figures.py         # Paper figure generation (7 figures)
│   └── figures/                        # Generated: PRISMA, study characteristics, gap analysis
├── docs/
│   ├── mamba_architecture.md           # Deep dive into Mamba SSM design
│   ├── systematic_review.md            # Review methodology & findings
│   └── fairness_explainability.md      # Responsible AI framework
├── 38_papers/                          # 38 reviewed PDF papers
├── Narrative review- Study protocol.docx
└── venv/                               # Python 3.14 virtual environment
```

---

## Quick Start

### 1. Train All Models

```bash
./venv/bin/python3 models/src/complete_pipeline.py
```

This runs the full pipeline:
- Loads and preprocesses the NHANES dataset
- Trains 7 models (Mamba, XGBoost, RF, LightGBM, LR, Soft Voting, Stacking)
- Computes metrics with 95% bootstrap CIs
- Runs SHAP explainability analysis
- Generates calibration curves
- Performs fairness audits by gender and race/ethnicity
- Produces model governance card
- Saves all results, figures, and the best model

**Outputs go to:**
- `models/results/` -- CSVs, model card, saved models
- `models/figures/` -- ROC curves, SHAP plots, confusion matrices

### 2. Generate Paper Figures

```bash
./venv/bin/python3 paper/generate_all_figures.py
```

Generates 7 publication-ready figures (300 DPI) in `paper/figures/`.

### 3. Compile the Paper

```bash
cd paper
pdflatex manuscript
bibtex manuscript
pdflatex manuscript
pdflatex manuscript
```

---

## Models Compared

| Model | AUC-ROC | 95% CI | Accuracy | F1 | MCC |
|-------|---------|--------|----------|----|-----|
| **XGBoost** | **0.942** | [0.931, 0.952] | 0.922 | 0.681 | 0.641 |
| LightGBM | 0.940 | [0.929, 0.951] | 0.920 | 0.674 | 0.634 |
| Soft Voting | 0.940 | [0.928, 0.951] | 0.918 | 0.676 | 0.625 |
| Stacking | 0.938 | [0.926, 0.949] | 0.919 | 0.669 | 0.628 |
| Random Forest | 0.935 | [0.923, 0.946] | 0.916 | 0.657 | 0.614 |
| Logistic Regression | 0.875 | [0.859, 0.891] | 0.878 | 0.575 | 0.498 |
| Mamba SSM | 0.770 | [0.747, 0.793] | 0.825 | 0.446 | 0.312 |

---

## Top Mortality Predictors (SHAP)

1. **Age (RIDAGEYR)** -- Monotonically increasing risk
2. **HbA1c (LBXGH)** -- J-shaped curve (very low and very high increase risk)
3. **eGFR** -- Reduced kidney function strongly predictive
4. **BMI (BMXBMI)** -- Non-linear; obesity paradox observed
5. **CVD History** -- Strong binary predictor

---

## Systematic Review Highlights

- **38 studies** reviewed (2022-2026) across 15 countries
- **Gap analysis** revealed critical deficiencies:
  - Explainability: 71% (mostly SHAP, but shallow)
  - External Validation: 29%
  - Calibration: 26%
  - Fairness Audits: 16%
  - Model Governance: 11%

---

## Documentation

| Document | Description |
|----------|-------------|
| [Data README](data/README.md) | Dataset columns, preprocessing, feature engineering |
| [Models README](models/README.md) | All 7 models, hyperparameters, training details |
| [Paper README](paper/README.md) | Manuscript structure, compilation, figure list |
| [Mamba Architecture](docs/mamba_architecture.md) | Deep dive into Mamba SSM design for tabular data |
| [Systematic Review](docs/systematic_review.md) | PRISMA protocol, search strategy, gap analysis |
| [Fairness & Explainability](docs/fairness_explainability.md) | Responsible AI framework details |

---

## Requirements

- Python 3.10+
- PyTorch, XGBoost, LightGBM, scikit-learn
- SHAP, matplotlib, seaborn, pandas, numpy
- LaTeX distribution (for paper compilation)

All dependencies are available in the included `venv/`.
