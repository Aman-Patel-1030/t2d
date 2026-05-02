# Documentation

## Overview

Detailed technical documentation for the T2D mortality prediction project. These files provide in-depth explanations of the methodology, architecture, and responsible AI framework.

## Files

| File | Description |
|------|-------------|
| [mamba_architecture.md](mamba_architecture.md) | Mamba SSM architecture deep dive: 5-stage MambaBlock internals, parameter count (~100K), selective scan mechanism, and analysis of why it underperforms on tabular data (AUC=0.770) |
| [systematic_review.md](systematic_review.md) | PRISMA 2020 systematic review: search strategy across 5 databases, inclusion/exclusion criteria, characteristics of 38 included studies, gap analysis across 5 responsible AI dimensions |
| [fairness_explainability.md](fairness_explainability.md) | Responsible AI framework: fairness audit (DPD, EOD by gender and race), SHAP explainability (global + local), calibration (ECE, Brier), and model governance (model card) |

## Quick Reference

### Gap Analysis (Core Finding)

| Dimension | Coverage in Literature | Our Study |
|-----------|----------------------|-----------|
| Explainability | 71% | SHAP global + local + clinical interpretation |
| External Validation | 29% | NHANES 10 cycles (1999-2018) |
| Calibration | 26% | Calibration curves + ECE + Brier |
| Fairness | 16% | DPD + EOD by gender and race/ethnicity |
| Governance | 11% | Complete model card per Mitchell et al. (2019) |

### Model Performance Summary

| Model | AUC-ROC | Brier | ECE |
|-------|---------|-------|-----|
| XGBoost | 0.942 | 0.058 | 0.024 |
| LightGBM | 0.940 | 0.059 | 0.026 |
| Random Forest | 0.935 | 0.063 | 0.031 |
| Soft Voting | 0.940 | 0.061 | 0.029 |
| Stacking | 0.938 | 0.062 | 0.028 |
| Logistic Regression | 0.875 | 0.082 | 0.045 |
| Mamba SSM | 0.770 | 0.118 | 0.078 |
