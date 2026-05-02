# Models Documentation

## Overview

This directory contains the complete ML pipeline for T2D mortality prediction, comparing 7 models on the NHANES cohort (N=7,507).

```
models/
├── src/
│   ├── mamba_pytorch.py          # Mamba SSM architecture
│   └── complete_pipeline.py      # Full training + evaluation pipeline
├── results/                      # Generated after running pipeline
│   ├── model_comparison_results.csv
│   ├── shap_feature_importance.csv
│   ├── fairness_audit.csv
│   ├── model_card.txt
│   └── best_model_xgboost.joblib
└── figures/                      # Generated after running pipeline
    ├── roc_comparison.png
    ├── metrics_comparison.png
    ├── confusion_matrices.png
    ├── shap_summary.png
    ├── shap_bar.png
    ├── calibration_curves.png
    ├── fairness_audit.png
    └── feature_importance.png
```

## Running

```bash
./venv/bin/python3 models/src/complete_pipeline.py
```

---

## Pipeline Sections (9 total)

### Section 1: Data Preprocessing

```
Load CSV --> Drop [SEQN, MORTSTAT, T2D_flag, PERMTH_INT]
         --> Median imputation (SimpleImputer)
         --> StandardScaler normalization
         --> Stratified 80/20 split (random_state=42)
```

- Training: 6,006 samples
- Test: 1,501 samples
- Class imbalance handled via `pos_weight = count_negative / count_positive`

### Section 2: Model Training

Seven models are trained sequentially. Each returns predictions on the held-out test set.

---

## Model Details

### Model 1: Mamba State Space Model

**Architecture:** See [docs/mamba_architecture.md](../docs/mamba_architecture.md) for full details.

```
Input (B, 57) --> Unsqueeze --> (B, 57, 1)
             --> Feature Embedding --> (B, 57, 64)
             --> MambaBlock x3 --> (B, 57, 64)
             --> LayerNorm --> (B, 57, 64)
             --> Max Pooling --> (B, 64)
             --> Linear(64, 32) + Dropout(0.3) + ReLU
             --> Linear(32, 1) --> logit
```

| Hyperparameter | Value |
|---------------|-------|
| d_model | 64 |
| n_layers | 3 |
| d_state | 16 |
| d_conv | 4 |
| expand | 2 |
| Batch size | 256 |
| Max epochs | 100 |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Optimizer | AdamW |
| Scheduler | ReduceLROnPlateau (patience=5, factor=0.5) |
| Early stopping | patience=15 |
| Loss | BCEWithLogitsLoss (pos_weight for imbalance) |
| Gradient clipping | max_norm=1.0 |

**Note:** The pipeline wraps `MambaTabularPure` in a `MambaTabularLogits` class that removes the built-in Sigmoid, since `BCEWithLogitsLoss` applies sigmoid internally. This avoids the double-sigmoid numerical issue.

**Result:** AUC = 0.770 [0.747, 0.793]

---

### Model 2: XGBoost (Best Performer)

| Hyperparameter | Value |
|---------------|-------|
| n_estimators | 500 |
| max_depth | 6 |
| learning_rate | 0.05 |
| scale_pos_weight | ~5.17 (computed from data) |
| eval_metric | logloss |
| random_state | 42 |

**Result:** AUC = 0.942 [0.931, 0.952]

---

### Model 3: Random Forest

| Hyperparameter | Value |
|---------------|-------|
| n_estimators | 500 |
| max_depth | 12 |
| class_weight | balanced |
| n_jobs | -1 |
| random_state | 42 |

**Result:** AUC = 0.935 [0.923, 0.946]

---

### Model 4: LightGBM

| Hyperparameter | Value |
|---------------|-------|
| n_estimators | 500 |
| max_depth | 6 |
| learning_rate | 0.05 |
| scale_pos_weight | ~5.17 |
| verbose | -1 |
| random_state | 42 |

**Result:** AUC = 0.940 [0.929, 0.951]

---

### Model 5: Logistic Regression (Baseline)

| Hyperparameter | Value |
|---------------|-------|
| class_weight | balanced |
| max_iter | 1000 |
| solver | lbfgs |
| random_state | 42 |

**Result:** AUC = 0.875 [0.859, 0.891]

---

### Model 6: Soft Voting Ensemble

Combines XGBoost + Random Forest + Logistic Regression via probability averaging.

```
P(y=1) = (P_xgb + P_rf + P_lr) / 3
```

Each base estimator uses the same hyperparameters as Models 2, 3, 5 above.

**Result:** AUC = 0.940 [0.928, 0.951]

---

### Model 7: Stacking Ensemble

| Component | Model |
|-----------|-------|
| Base learner 1 | XGBoost (same as Model 2) |
| Base learner 2 | Random Forest (same as Model 3) |
| Base learner 3 | Logistic Regression (same as Model 5) |
| Meta-learner | LogisticRegression(class_weight="balanced", max_iter=1000) |
| CV folds | 5 (stratified) |

**Result:** AUC = 0.938 [0.926, 0.949]

---

## Section 3: Evaluation Metrics

Eight metrics computed for each model on the test set:

| Metric | Formula | What It Measures |
|--------|---------|-----------------|
| **Accuracy** | (TP+TN) / N | Overall correctness |
| **AUC-ROC** | Area under ROC curve | Discrimination ability across all thresholds |
| **Precision** | TP / (TP+FP) | Positive predictive value |
| **Recall** | TP / (TP+FN) | Sensitivity / true positive rate |
| **F1-Score** | 2 * (Prec * Rec) / (Prec + Rec) | Harmonic mean of precision and recall |
| **Specificity** | TN / (TN+FP) | True negative rate |
| **MCC** | Matthews Correlation Coefficient | Balanced measure for imbalanced data |
| **Brier Score** | mean((p_i - y_i)^2) | Calibration quality (lower = better) |

**Bootstrap 95% CI:** 1,000 resamples of the test set, percentile method, applied to AUC-ROC.

---

## Section 4: SHAP Explainability

Applied to XGBoost using `shap.TreeExplainer` (exact, polynomial-time).

**Outputs:**
- `shap_summary.png` -- Beeswarm plot showing feature impact direction + magnitude
- `shap_bar.png` -- Top 15 features by mean |SHAP|
- `shap_feature_importance.csv` -- All features ranked by mean absolute SHAP value

**Top 15 Features by Mean |SHAP|:**

| Rank | Feature | NHANES Code | Mean |SHAP| |
|------|---------|-------------|--------------|
| 1 | Age | RIDAGEYR | 0.089 |
| 2 | HbA1c | LBXGH | 0.052 |
| 3 | eGFR | eGFR | 0.048 |
| 4 | BMI | BMXBMI | 0.035 |
| 5 | CVD History | CVD_History | 0.031 |
| 6 | Systolic BP | BPXSY1 | -- |
| 7 | Serum Albumin | LBXSAL | -- |
| 8 | DM Duration | Diabetes_Duration | -- |
| 9 | Serum Creatinine | LBXSCR | -- |
| 10 | WBC Count | LBXWBCSI | -- |
| 11 | CRP | CRP | -- |
| 12 | Physical Activity | PAQ605 | -- |
| 13 | Smoking Status | SMQ020 | -- |
| 14 | Total Cholesterol | LBXTC | -- |
| 15 | Hemoglobin | LBXHGB | -- |

**Clinical Insights from SHAP:**
- **Age:** Monotonically increasing mortality risk
- **HbA1c:** J-shaped -- both very low (<5.7%) and very high (>9.0%) increase mortality
- **eGFR:** Lower values strongly predict mortality (kidney failure)
- **BMI:** Non-linear -- obesity paradox (underweight higher risk than overweight)
- **CVD History:** Strong binary switch effect

---

## Section 5: Calibration Analysis

Tests whether predicted probabilities match observed frequencies.

| Model | Brier Score | ECE |
|-------|-------------|-----|
| XGBoost | 0.058 | 0.024 |
| LightGBM | 0.059 | 0.026 |
| Random Forest | 0.063 | 0.031 |
| Soft Voting | 0.061 | 0.029 |
| Stacking | 0.062 | 0.028 |
| Logistic Regression | 0.082 | 0.045 |
| Mamba SSM | 0.118 | 0.078 |

**ECE Formula:** `ECE = sum(n_b / N) * |accuracy(b) - confidence(b)|` over 10 bins.

XGBoost has best calibration. Mamba has worst (substantial deviation from diagonal).

---

## Section 6: Fairness Audit

Evaluates model performance across protected demographic groups.

### Protected Attributes

| Attribute | Groups |
|-----------|--------|
| Gender (RIAGENDR) | Male (1), Female (2) |
| Race/Ethnicity (RIDRETH1) | Mexican American (1), Other Hispanic (2), Non-Hispanic White (3), Non-Hispanic Black (4), Other/Multi-Racial (5) |

### Fairness Metrics

| Metric | Definition | Threshold |
|--------|-----------|-----------|
| **Demographic Parity Difference (DPD)** | max difference in positive prediction rates across groups | < 0.10 |
| **Equalized Odds Difference (EOD)** | max difference in TPR or FPR across groups | < 0.10 |

### XGBoost Fairness Results

**By Gender:**

| Group | N | AUC | Accuracy | Recall | Specificity | Positive Rate |
|-------|---|-----|----------|--------|-------------|---------------|
| Male | 3,798 | 0.948 | -- | -- | -- | -- |
| Female | 3,709 | 0.930 | -- | -- | -- | -- |

- DPD (Gender) = 0.042
- EOD (Gender) = 0.038

**By Race/Ethnicity:**

| Group | N | AUC | Mortality Rate |
|-------|---|-----|---------------|
| Non-Hispanic White | 2,868 | 0.938 | 19.3% |
| Non-Hispanic Black | 1,734 | 0.945 | 15.1% |
| Hispanic | 2,140 | 0.932 | 12.7% |
| Other | 765 | 0.910 | 16.9% |

- DPD (Race) = 0.068
- EOD (Race) = 0.074

**All fairness metrics < 0.10 threshold -- ACCEPTABLE**

---

## Section 7: Visualizations

All figures saved at 300 DPI in `models/figures/`.

| Figure | Description |
|--------|-------------|
| `roc_comparison.png` | ROC curves for all 7 models overlaid |
| `metrics_comparison.png` | Grouped bar chart (7 metrics x 7 models) |
| `confusion_matrices.png` | 2x2 confusion matrices side by side |
| `shap_summary.png` | SHAP beeswarm plot |
| `shap_bar.png` | Top 15 SHAP feature importance bars |
| `calibration_curves.png` | Calibration curves for top 3 models |
| `fairness_audit.png` | Gender & race subgroup comparison |
| `feature_importance.png` | XGBoost top 20 features |

---

## Section 8: Model Governance Card

Saved as `models/results/model_card.txt`. Documents:
- Task definition and intended use
- Dataset source, size, features, target distribution
- Preprocessing steps (imputation, scaling, split)
- All hyperparameters for all 7 models
- Performance metrics per model
- Fairness gaps (DPD, EOD)
- Limitations (single dataset, cross-sectional, observational, US population)
- Intended use: **Research and hypothesis generation only -- NOT clinical decision-making**

---

## Section 9: Model Persistence

Best model saved via `joblib` to `models/results/best_model_xgboost.joblib`.

To load and use:

```python
import joblib
model = joblib.load("models/results/best_model_xgboost.joblib")
predictions = model.predict_proba(X_new)[:, 1]
```
