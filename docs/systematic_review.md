# Systematic Review: ML for T2D Prediction (2022-2026)

## Overview

A systematic review of **38 peer-reviewed studies** (2022-2026) on machine learning applications for Type 2 Diabetes prediction, conducted following **PRISMA 2020 guidelines**.

---

## Search Strategy

### Databases Searched

| Database | Records Found |
|----------|--------------|
| PubMed | 312 |
| Scopus | 245 |
| Web of Science | 156 |
| IEEE Xplore | 78 |
| Google Scholar / Other | 56 |
| **Total** | **847** |

### Search Period

January 2022 -- March 2026

### Search Terms (3 Concept Groups)

**Group 1 -- Disease:**
`"type 2 diabetes" OR "T2DM" OR "type II diabetes" OR "non-insulin dependent diabetes"`

**Group 2 -- Method:**
`"machine learning" OR "deep learning" OR "artificial intelligence" OR "random forest" OR "XGBoost" OR "neural network" OR "ensemble" OR "gradient boosting" OR "support vector machine" OR "transformer"`

**Group 3 -- Outcome:**
`"prediction" OR "risk" OR "mortality" OR "complication" OR "onset" OR "prognosis" OR "classification" OR "risk stratification"`

**Combined:** Group 1 AND Group 2 AND Group 3

### Inter-Rater Reliability

Cohen's kappa = **0.87** (excellent agreement)

---

## PRISMA Flow

```
IDENTIFICATION
    Records identified (n=847)
    Duplicates removed (n=234)
                |
SCREENING       v
    Records screened (n=613)
    Excluded by title/abstract (n=489)
                |
ELIGIBILITY     v
    Full-text assessed (n=124)
    Full-text excluded (n=86):
        - Not T2D specific: 31
        - No ML component: 24
        - Review/editorial/letter: 18
        - Insufficient reporting: 13
                |
INCLUDED        v
    Studies in final synthesis (n=38)
```

---

## Inclusion / Exclusion Criteria

### Inclusion

1. Original research article (peer-reviewed or preprint with sufficient detail)
2. Uses at least one ML/DL model
3. Applies to Type 2 Diabetes (prediction, management, complication, mortality, cost)
4. Published between January 2022 and March 2026
5. Reports at least one quantitative performance metric
6. Written in English

### Exclusion

1. Review articles, editorials, letters, commentaries
2. Exclusively Type 1 diabetes or gestational diabetes
3. Image-only diagnosis (retinal imaging without clinical features)
4. Conference abstracts without full methodology
5. Sample size < 100

---

## Quality Assessment

**Tool:** PROBAST (Prediction model Risk Of Bias Assessment Tool)

Evaluates 4 domains:
1. **Participants** -- appropriate study design and inclusion criteria
2. **Predictors** -- features defined and measured appropriately
3. **Outcome** -- clearly defined, measured without knowledge of predictors
4. **Analysis** -- appropriate modeling, validation, handling of missing data

---

## Characteristics of 38 Included Studies

### Geographic Distribution

| Country | Studies | Percentage |
|---------|---------|-----------|
| China | 17 | 45% |
| USA | 6 | 15% |
| Iran | 4 | 10% |
| South Korea | 3 | 8% |
| India | 3 | 8% |
| Japan | 2 | 5% |
| Others (Taiwan, Thailand, Canada, Rwanda, Singapore, Italy, UK, Malaysia, Vietnam) | 3 | 8% |

### Publication Year

| Year | Studies |
|------|---------|
| 2022 | 3 |
| 2023 | 4 |
| 2024 | 8 |
| 2025 | 18 |
| 2026 | 5 |

### Sample Sizes

| Range | Studies |
|-------|---------|
| < 1,000 | 5 |
| 1,000 - 10,000 | 17 |
| 10,000 - 100,000 | 10 |
| > 100,000 | 4 |
| Not Applicable (reviews) | 2 |

**Range:** 320 (smallest) to 13.5 million (largest)
**Median:** ~8,240

### Prediction Tasks

| Task | Studies | Percentage |
|------|---------|-----------|
| Onset / Risk Prediction | 15 | 40% |
| Complications | 13 | 35% |
| Mortality | 4 | 10% |
| Cost / Utilization | 4 | 10% |
| Other (subtyping, progression) | 2 | 5% |

### Complication Subtypes (13 studies)

| Complication | Studies |
|-------------|---------|
| Nephropathy / DKD | 4 |
| Cardiovascular Disease | 3 |
| Neuropathy | 2 |
| Retinopathy | 1 |
| Hypoglycemia | 2 |
| Foot Ulcer | 1 |

### Data Sources

| Source Type | Studies | Percentage |
|------------|---------|-----------|
| Hospital EHR | 16 | 42% |
| Public datasets (NHANES, Kaggle, PIMA) | 8 | 21% |
| National survey / registry | 5 | 13% |
| Claims data | 3 | 8% |
| Multi-center | 3 | 8% |
| Systematic review | 3 | 8% |

---

## ML Models Used Across Studies

| Model | Studies Using | Percentage |
|-------|--------------|-----------|
| XGBoost | 23 | 60% |
| Random Forest | 20 | 53% |
| Logistic Regression | 18 | 47% |
| Deep Learning (MLP, DNN) | 14 | 37% |
| LightGBM | 12 | 32% |
| SVM | 9 | 24% |
| CatBoost | 5 | 13% |
| LSTM / GRU / RNN | 4 | 11% |
| Transformer | 3 | 8% |
| Naive Bayes | 3 | 8% |
| Decision Tree | 4 | 11% |

**Dominant finding:** XGBoost and Random Forest are the most commonly used models across all T2D prediction tasks.

---

## Gap Analysis: Responsible AI Practices

This is the core contribution of the systematic review. Five dimensions of responsible AI were evaluated:

### Summary

| Dimension | Studies Reporting "Yes" | Percentage |
|-----------|----------------------|-----------|
| Explainability (any XAI) | 27 / 38 | 71% |
| External Validation | 11 / 38 | 29% |
| Calibration | 10 / 38 | 26% |
| Fairness Audits | 6 / 38 | 16% |
| Governance Documentation | 4 / 38 | 11% |

### Detailed Breakdown

#### Explainability (71%)

| XAI Method | Studies |
|-----------|---------|
| SHAP | 19 (70% of XAI studies) |
| Feature Importance (intrinsic) | 8 |
| LIME | 4 |
| Integrated Gradients | 2 |
| Partial Dependence Plots | 3 |
| Attention Visualization | 2 |

**Scope:** Global only: 12, Both global + local: 8, Local only: 0

**Gap:** Only 21% provide patient-level local explanations. Only 13% translate SHAP values into clinical recommendations.

#### External Validation (29%)

| Type | Studies |
|------|---------|
| Geographic (different site) | 3 |
| Temporal (different time period) | 7 |
| Both | 1 |
| None | 27 |

**Gap:** 71% of studies have NO external validation. Models are tested only on held-out data from the same source.

#### Calibration (26%)

| Method | Studies |
|--------|---------|
| Calibration curves | 6 |
| Brier score | 4 |
| Hosmer-Lemeshow | 3 |
| ECE | 2 |
| None | 28 |

**Gap:** 74% do not report any calibration metric. Without calibration, predicted probabilities cannot be trusted for clinical risk communication.

#### Fairness Audits (16%)

| Subgroups Evaluated | Studies |
|--------------------|---------|
| Sex / Gender | 5 |
| Age groups | 3 |
| Race / Ethnicity | 2 |
| Socioeconomic | 1 |
| T2D endotypes | 1 |

**Formal fairness metrics used:** Only 2 studies (demographic parity, equalized odds)

**Gap:** 84% of studies do not evaluate whether their model performs equitably across demographic groups. This is especially concerning given known racial bias in algorithms (Obermeyer et al., 2019).

#### Governance Documentation (11%)

| Type | Studies |
|------|---------|
| Web application | 3 |
| Open-source code | 1 |
| Model card | 0 |
| Datasheet for datasets | 0 |
| Risk management plan | 0 |

**Gap:** ZERO studies provided a complete model card (Mitchell et al., 2019). This is the largest gap.

---

## Synthesis by Performance

### Onset Prediction (15 studies)

- **AUC Range:** 0.72 - 0.95
- **Best Models:** XGBoost, LightGBM, ensemble methods
- **Top Features:** Fasting glucose, HbA1c, BMI, age, family history, lipids
- **Best Study:** Lee et al. (2025) -- N=13.5M, AUC=0.85, 3-country validation

### Complication Prediction (13 studies)

- **AUC Range:** 0.68 - 0.92
- **Best Models:** XGBoost, RF, deep learning competitive for some subtypes
- **Top Features:** HbA1c, duration, creatinine/eGFR, blood pressure, lipids
- **Best Study:** Xu et al. (2025) -- CVD prediction in NHANES, AUC=0.87

### Mortality Prediction (4 studies)

- **AUC Range:** 0.76 - 0.93
- **Best Models:** XGBoost, ensemble methods
- **Top Features:** Age, kidney function (eGFR, creatinine), CVD history, HbA1c
- **Our Study:** AUC=0.942 (upper range), N=7,507

### Cost Prediction (4 studies)

- **Models:** RF, XGBoost, Prophet, MLP
- **Metrics:** R^2, MAE, cost reduction percentages
- **Limited:** Few studies, heterogeneous outcomes

---

## Key Takeaways

1. **XGBoost dominates:** Used in 60% of studies and consistently among top performers
2. **Explainability is common but shallow:** SHAP is widespread but rarely translates to clinical actionability
3. **Fairness is critically neglected:** Only 16% even check for demographic disparities
4. **External validation is rare:** Most models are never tested outside their training environment
5. **Governance is almost absent:** No study provides a complete model card
6. **Geographic bias:** 45% of studies from China; US, European, African populations underrepresented
7. **Deep learning shows no advantage on tabular:** Tree-based models consistently match or outperform DL on structured clinical data
