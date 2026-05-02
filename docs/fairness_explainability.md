# Responsible AI Framework: Fairness, Explainability, Calibration & Governance

## Overview

This project addresses the **four critical gaps** identified in the systematic review of 38 T2D prediction studies:

| Gap | Literature Coverage | Our Study |
|-----|-------------------|-----------|
| Explainability | 71% (mostly shallow) | SHAP: global + local + clinical interpretation |
| External Validation | 29% | NHANES 10 cycles (1999-2018) as implicit temporal span |
| Calibration | 26% | Calibration curves + ECE + Brier score for all models |
| Fairness | 16% | DPD + EOD by gender and race/ethnicity |
| Governance | 11% | Complete model card per Mitchell et al. (2019) |

---

## 1. Fairness Audit

### Why Fairness Matters in Clinical ML

ML models trained on historical health data can inherit and amplify existing disparities. Obermeyer et al. (2019) demonstrated that a widely-used clinical algorithm systematically underestimated illness severity in Black patients, affecting millions of decisions. In diabetes specifically:

- T2D prevalence varies by race/ethnicity (higher in Hispanic and Black populations)
- Access to care and follow-up differs by socioeconomic status
- Mortality rates differ by gender and race even after controlling for severity
- A model that performs well on average but poorly for a subgroup can **worsen health inequities**

### Protected Attributes Evaluated

| Attribute | Source | Groups |
|-----------|--------|--------|
| **Gender** | RIAGENDR | Male (1), Female (2) |
| **Race/Ethnicity** | RIDRETH1 | Mexican American (1), Other Hispanic (2), Non-Hispanic White (3), Non-Hispanic Black (4), Other/Multi-Racial (5) |

### Fairness Metrics

#### Demographic Parity Difference (DPD)

**Definition:** The maximum absolute difference in positive prediction rates across groups.

```
DPD = max |P(Y_hat=1 | A=a) - P(Y_hat=1 | A=b)|
      a,b

where A is the protected attribute, Y_hat is the model prediction
```

**Interpretation:** DPD = 0 means the model predicts positive at the same rate for all groups. DPD > 0.10 is considered concerning.

**Limitation:** Does not account for differences in base rates (actual prevalence may differ between groups).

#### Equalized Odds Difference (EOD)

**Definition:** The maximum absolute difference in True Positive Rate (TPR) or False Positive Rate (FPR) across groups.

```
EOD = max( max|TPR_a - TPR_b|, max|FPR_a - FPR_b| )
      a,b                    a,b

TPR = P(Y_hat=1 | Y=1, A=a)    (sensitivity per group)
FPR = P(Y_hat=1 | Y=0, A=a)    (false alarm per group)
```

**Interpretation:** EOD = 0 means the model has equal sensitivity AND equal false positive rates for all groups. EOD > 0.10 is considered concerning.

**Advantage over DPD:** Accounts for actual outcome differences between groups.

### Results (XGBoost -- Best Model)

#### Gender Fairness

| Metric | Male | Female | Gap |
|--------|------|--------|-----|
| N | 3,798 | 3,709 | -- |
| Mortality Rate | 17.8% | 14.5% | 3.3% |
| AUC | 0.948 | 0.930 | 0.018 |
| **DPD** | -- | -- | **0.042** |
| **EOD** | -- | -- | **0.038** |

Both DPD (0.042) and EOD (0.038) are **well below the 0.10 threshold**.

The model performs slightly better for males (AUC 0.948 vs 0.930), which correlates with the higher mortality rate in males providing more positive examples for learning.

#### Race/Ethnicity Fairness

| Group | N | Mortality Rate | AUC |
|-------|---|---------------|-----|
| Non-Hispanic White | 2,868 | 19.3% | 0.938 |
| Non-Hispanic Black | 1,734 | 15.1% | 0.945 |
| Hispanic | 2,140 | 12.7% | 0.932 |
| Other/Multi-Racial | 765 | 16.9% | 0.910 |

| Metric | Value | Status |
|--------|-------|--------|
| **DPD (Race)** | **0.068** | Below 0.10 |
| **EOD (Race)** | **0.074** | Below 0.10 |

The "Other/Multi-Racial" group has the lowest AUC (0.910), likely due to:
- Smallest sample size (765)
- Heterogeneous composition
- Less representation in training data

**All fairness metrics pass the 0.10 threshold**, but the race/ethnicity gaps (0.068, 0.074) are closer to the boundary and warrant monitoring.

---

## 2. Explainability (SHAP)

### What is SHAP?

**SHapley Additive exPlanations (SHAP)** is a game-theoretic approach to explain individual predictions. For each prediction, SHAP assigns each feature a value representing its contribution to pushing the prediction away from the average.

**Properties:**
- **Local accuracy:** SHAP values sum to the difference between the prediction and the average prediction
- **Consistency:** If a feature's contribution increases, its SHAP value does not decrease
- **Missingness:** Features with no impact have SHAP value = 0

### Implementation

For XGBoost, we use `shap.TreeExplainer` which computes **exact** SHAP values in polynomial time (not approximations).

### Global Explanations (Population Level)

**Top 5 Features by Mean |SHAP|:**

#### 1. Age (RIDAGEYR) -- Mean |SHAP| = 0.089

**Pattern:** Monotonically increasing. Every additional year of age increases mortality risk.

**Clinical interpretation:** Age is the single strongest predictor. The relationship is nearly linear after age 50, with accelerating risk after 70. This is consistent with biological aging, accumulated comorbidities, and declining physiological reserve.

#### 2. HbA1c (LBXGH) -- Mean |SHAP| = 0.052

**Pattern:** J-shaped curve.
- HbA1c < 5.7%: Moderately elevated risk (possible overtreatment or cachexia)
- HbA1c 6.0-7.5%: Lowest risk zone
- HbA1c > 9.0%: Sharply elevated risk

**Clinical interpretation:** The J-shape is clinically meaningful -- very low HbA1c in T2D patients may indicate malnutrition, cachexia, or aggressive treatment causing hypoglycemia, all of which increase mortality. Very high HbA1c indicates poor glycemic control.

#### 3. eGFR -- Mean |SHAP| = 0.048

**Pattern:** Monotonically decreasing. Lower eGFR = higher mortality risk.
- eGFR > 90: Minimal risk contribution
- eGFR 30-60: Moderate risk increase
- eGFR < 30: Strong mortality signal

**Clinical interpretation:** Kidney function is a critical prognostic marker in T2D. CKD stages 3-5 independently predict mortality. eGFR captures the combined effect of diabetes-related nephropathy and cardiovascular burden.

#### 4. BMI (BMXBMI) -- Mean |SHAP| = 0.035

**Pattern:** Non-linear (U-shaped). The "obesity paradox":
- BMI < 22: Elevated risk (underweight, frailty, sarcopenia)
- BMI 25-32: Lowest risk
- BMI > 35: Moderately elevated risk

**Clinical interpretation:** In T2D patients, moderate overweight appears protective compared to normal or underweight. This "obesity paradox" is well-documented in cardiovascular and diabetes literature and likely reflects confounding by illness severity (sicker patients lose weight).

#### 5. CVD History -- Mean |SHAP| = 0.031

**Pattern:** Binary switch. Presence of any cardiovascular disease history (CHF, CHD, MI, stroke) substantially increases predicted mortality.

**Clinical interpretation:** CVD is the leading cause of death in T2D (50-80% of deaths). A history of any cardiovascular event is a strong and direct predictor.

### Local Explanations (Individual Level)

For any individual patient, SHAP provides a force plot showing which features pushed their prediction toward higher or lower risk. Example for a high-risk patient:

```
Base value (16.2% average mortality)
    + Age 78 years:        +0.15  (much older)
    + eGFR 28:             +0.12  (severe kidney disease)
    + CVD History = Yes:   +0.08  (prior cardiovascular event)
    + HbA1c 9.2%:          +0.06  (poor glycemic control)
    - BMI 31.5:            -0.02  (mildly protective)
    = Predicted risk:      ~55%
```

---

## 3. Calibration

### What is Calibration?

A model is well-calibrated if predicted probabilities match observed frequencies. If the model says "30% risk," approximately 30% of such patients should actually die.

**Why it matters:** In clinical settings, predictions are often communicated as risk percentages. Miscalibrated models mislead both clinicians and patients.

### Metrics

#### Brier Score

```
Brier = (1/N) * sum( (p_i - y_i)^2 )

where p_i = predicted probability, y_i = actual outcome (0 or 1)
```

**Range:** 0 (perfect) to 1 (worst). Captures both discrimination and calibration.

#### Expected Calibration Error (ECE)

```
ECE = sum( (n_b / N) * |accuracy(b) - confidence(b)| )

where b iterates over 10 equal-width probability bins
```

**Range:** 0 (perfect calibration) to 1 (worst). Only measures calibration, not discrimination.

### Results

| Model | Brier Score | ECE | Interpretation |
|-------|-------------|-----|----------------|
| XGBoost | **0.058** | **0.024** | Excellent calibration |
| LightGBM | 0.059 | 0.026 | Excellent calibration |
| Soft Voting | 0.061 | 0.029 | Good calibration |
| Stacking | 0.062 | 0.028 | Good calibration |
| Random Forest | 0.063 | 0.031 | Good calibration |
| Logistic Regression | 0.082 | 0.045 | Fair -- systematic underestimation at high risk |
| Mamba SSM | 0.118 | 0.078 | Poor -- substantial deviation from diagonal |

**Observation:** XGBoost and LightGBM are both well-calibrated out of the box for this task. Mamba has the worst calibration (ECE 0.078), likely because its probability estimates are poorly distributed.

---

## 4. Model Governance

### What is a Model Card?

A model card (Mitchell et al., 2019) is a standardized document that accompanies a trained model and provides:

1. **Model details:** Architecture, version, developers, date
2. **Intended use:** Primary use cases and out-of-scope uses
3. **Factors:** Relevant demographic and clinical factors
4. **Metrics:** Performance measures with confidence intervals
5. **Evaluation data:** Description of test set
6. **Training data:** Description of training data and splits
7. **Ethical considerations:** Bias, fairness, and limitations
8. **Caveats and recommendations:** When NOT to use the model

### Our Model Card (XGBoost -- Best Model)

**Saved to:** `models/results/model_card.txt`

**Key sections included:**

```
MODEL CARD -- XGBoost T2D Mortality Prediction
================================================

TASK:           Binary mortality prediction in Type 2 Diabetes patients
BEST MODEL:     XGBoost
FRAMEWORK:      XGBoost 2.x + scikit-learn

DATASET:        NHANES 1999-2018 (10 survey cycles)
SAMPLES:        7,507 total (6,006 train / 1,501 test)
FEATURES:       57 (demographics, labs, clinical, computed)
TARGET:         MORTSTAT (0=alive 83.8%, 1=deceased 16.2%)

PREPROCESSING:  Median imputation, StandardScaler, 80/20 stratified split

PERFORMANCE (Test Set):
    AUC-ROC:    0.942 [0.931, 0.952]
    Accuracy:   0.922
    Precision:  0.764
    Recall:     0.614
    F1-Score:   0.681
    Brier:      0.058
    ECE:        0.024

FAIRNESS:
    DPD (Gender):     0.042 (< 0.10 threshold)
    EOD (Gender):     0.038 (< 0.10 threshold)
    DPD (Race):       0.068 (< 0.10 threshold)
    EOD (Race):       0.074 (< 0.10 threshold)

LIMITATIONS:
    - Single data source (NHANES, US population only)
    - No true external validation on independent cohort
    - Cross-sectional features (no temporal trajectories)
    - Observational data (cannot infer causation)
    - Survey sampling weights not incorporated
    - Mortality linked through 2019 (pre-COVID)

INTENDED USE:
    Research and hypothesis generation ONLY.
    NOT validated for clinical decision-making.
    NOT a diagnostic or prognostic tool for individual patients.

RECOMMENDATIONS:
    - Validate on external cohorts before any deployment
    - Monitor fairness metrics if deployed, especially for underrepresented groups
    - Recalibrate periodically as population demographics shift
    - Integrate with clinical judgment, never use as standalone
```

### Why Governance Matters

- **Regulatory compliance:** EU AI Act classifies health AI as "high-risk" requiring transparency documentation
- **Reproducibility:** Model cards enable others to understand and reproduce results
- **Accountability:** Clear documentation of limitations prevents misuse
- **Trust:** Clinicians are more likely to adopt transparent tools
- **The gap:** Only 11% of reviewed studies provide ANY governance documentation, and ZERO provide a complete model card

---

## Putting It All Together

Our Responsible AI framework provides a **four-pillar evaluation** that goes beyond standard accuracy metrics:

```
                    Standard ML Evaluation
                    ----------------------
                    AUC, Accuracy, F1, etc.
                            |
            +-----------+---+---+-----------+
            |           |       |           |
        FAIRNESS    EXPLAIN.  CALIBR.   GOVERNANCE
        DPD, EOD    SHAP      ECE,      Model Card
        by gender   Global +  Brier     Intended use
        & race      Local     curves    Limitations
            |           |       |           |
            +-----------+---+---+-----------+
                            |
                    Responsible AI Score
                    ---------------------
                    Ready for research use?
                    Ready for clinical pilot?
                    Ready for deployment?
```

**Our assessment:** The XGBoost model passes all four pillars for **research use**. It would require external validation and prospective testing before any clinical pilot consideration.
