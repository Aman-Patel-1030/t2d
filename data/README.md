# Data Documentation

## Files

| File | Rows | Columns | Description |
|------|------|---------|-------------|
| `type2_dataset_final_clean.csv` | 7,507 | 57 | NHANES T2D cohort with mortality outcome |
| `evidence_extraction.csv` | 38 | 60+ | Systematic review data extraction from 38 papers |

---

## 1. NHANES T2D Cohort (`type2_dataset_final_clean.csv`)

### Source

**National Health and Nutrition Examination Survey (NHANES)**, 1999-2018 (10 survey cycles). Nationally representative cross-sectional survey of the US civilian population, linked to the **National Death Index (NDI)** through December 2019 for mortality ascertainment.

### Cohort Selection Criteria

- Age >= 18 years
- Type 2 Diabetes confirmed by ANY of:
  - Physician diagnosis
  - Oral hypoglycemic or insulin use
  - HbA1c >= 6.5%
  - Fasting plasma glucose >= 126 mg/dL
- Excluded: Type 1 diabetes, gestational diabetes only, >30% missing features

### Target Variable

| Column | Values | Description |
|--------|--------|-------------|
| `MORTSTAT` | 0 = Alive, 1 = Deceased | All-cause mortality via NDI linkage |

**Class distribution:** 6,291 alive (83.8%) vs 1,216 deceased (16.2%) -- **imbalance ratio 5.2:1**

### Feature Categories

#### Identifiers (dropped during training)

| Column | Description | Usage |
|--------|-------------|-------|
| `SEQN` | NHANES respondent sequence number | Dropped |
| `T2D_flag` | T2D inclusion flag | Dropped |
| `PERMTH_INT` | Person-months of follow-up | Dropped |
| `MORTSTAT` | Mortality status | Target variable |

#### Demographics (8 features)

| Column | Description | Values/Range |
|--------|-------------|--------------|
| `RIDAGEYR` | Age in years | 18-85 |
| `RIAGENDR` | Gender | 1=Male, 2=Female |
| `RIDRETH1` | Race/Ethnicity | 1=Mexican American, 2=Other Hispanic, 3=Non-Hispanic White, 4=Non-Hispanic Black, 5=Other/Multi-Racial |

#### Anthropometric (6 features)

| Column | Description | Unit |
|--------|-------------|------|
| `BMXBMI` | Body Mass Index | kg/m^2 |
| `BMXWAIST` | Waist circumference | cm |
| `BMXWT` | Weight | kg |
| `BMXHT` | Height | cm |

#### Vital Signs (2 features)

| Column | Description | Unit |
|--------|-------------|------|
| `BPXSY1` | Systolic blood pressure | mmHg |
| `BPXDI1` | Diastolic blood pressure | mmHg |

#### Laboratory (22 features)

| Column | Description | Unit |
|--------|-------------|------|
| `LBXGH` | Glycohemoglobin (HbA1c) | % |
| `LBXGLU` | Fasting plasma glucose | mg/dL |
| `LBDHDD` | HDL cholesterol | mg/dL |
| `LBDLDL` | LDL cholesterol | mg/dL |
| `LBXTR` | Triglycerides | mg/dL |
| `LBXTC` | Total cholesterol | mg/dL |
| `LBXSCR` | Serum creatinine | mg/dL |
| `LBXSAL` | Serum albumin | g/dL |
| `LBXSBU` | Blood urea nitrogen | mg/dL |
| `URXUMA` | Urine albumin | mg/L |
| `URXUCR` | Urine creatinine | mg/dL |
| `LBXHGB` | Hemoglobin | g/dL |
| `LBXWBCSI` | White blood cell count | 1000 cells/uL |
| `LBXPLTSI` | Platelet count | 1000 cells/uL |

#### Clinical (16 features)

| Column | Description | Values |
|--------|-------------|--------|
| `DID040` | Age at diabetes diagnosis | Years |
| `DIQ050` | Taking insulin? | 1=Yes, 2=No |
| `DIQ070` | Taking oral diabetes meds? | 1=Yes, 2=No |
| `MCQ160B` | Ever told had CHF? | 1=Yes, 2=No |
| `MCQ160C` | Ever told had CHD? | 1=Yes, 2=No |
| `MCQ160E` | Ever told had heart attack? | 1=Yes, 2=No |
| `MCQ160F` | Ever told had stroke? | 1=Yes, 2=No |
| `SMQ020` | Smoked 100+ cigarettes in life? | 1=Yes, 2=No |
| `ALQ101` | Had 12+ alcohol drinks in past year? | 1=Yes, 2=No |
| `PAQ605` | Vigorous recreation activities? | 1=Yes, 2=No |

#### Computed / Engineered Features (8+ features)

| Column | Formula | Clinical Meaning |
|--------|---------|-----------------|
| `Diabetes_Duration` | `RIDAGEYR - DID040` | Years since diagnosis |
| `eGFR` | CKD-EPI equation from creatinine, age, sex, race | Estimated glomerular filtration rate (mL/min/1.73m^2) |
| `UACR` | `URXUMA / URXUCR` | Urine albumin-to-creatinine ratio (mg/g) |
| `CKD_stage` | From eGFR thresholds | Chronic kidney disease stage (1-5) |
| `CVD_History` | OR of MCQ160B/C/E/F | Any cardiovascular disease history (0/1) |
| `insulin_use` | From DIQ050 | Binary insulin use flag |
| `oral_dm_use` | From DIQ070 | Binary oral medication flag |
| `age_sq` | `RIDAGEYR^2` | Quadratic age term |
| `pulse_pressure` | `BPXSY1 - BPXDI1` | Pulse pressure (mmHg) |
| `waist_bmi_ratio` | `BMXWAIST / BMXBMI` | Central obesity indicator |
| `tg_hdl_ratio` | `LBXTR / LBDHDD` | Atherogenic index |
| `non_hdl` | `LBXTC - LBDHDD` | Non-HDL cholesterol |
| `metabolic_load` | Composite of metabolic markers | Overall metabolic burden score |
| `age_hba1c` | `RIDAGEYR * LBXGH` | Age-glycemic interaction |
| `egfr_albumin_ratio` | `eGFR / LBXSAL` | Kidney-nutrition interaction |
| `uacr_log` | `log(UACR + 1)` | Log-transformed UACR |
| `duration_age_ratio` | `Diabetes_Duration / RIDAGEYR` | Proportion of life with diabetes |
| `cvd_kidney_risk` | `CVD_History * (5 - CKD_stage)` | Combined cardiovascular-renal risk |

### Key Cohort Statistics

| Characteristic | Deceased (n=1,216) | Alive (n=6,291) |
|---------------|-------------------|-----------------|
| Age (years) | 72.5 +/- 10.1 | 59.2 +/- 13.5 |
| Male (%) | 55.5% | 49.6% |
| BMI (kg/m^2) | 29.8 +/- 6.6 | 32.6 +/- 7.5 |
| HbA1c (%) | 7.6 +/- 1.9 | 7.3 +/- 1.6 |
| eGFR (mL/min) | 57.4 +/- 28.1 | 78.2 +/- 24.5 |
| SBP (mmHg) | 141.5 +/- 22.3 | 132.8 +/- 19.5 |
| CVD History (%) | 48.4% | 20.5% |
| CKD Stage >= 3 (%) | 51.6% | 21.0% |
| Insulin Use (%) | 29.9% | 22.8% |
| DM Duration (yrs) | 14.8 +/- 11.2 | 9.3 +/- 8.8 |

### Preprocessing Applied

1. **Missing Values:** Median imputation via `SimpleImputer(strategy="median")`
2. **Scaling:** `StandardScaler` (zero mean, unit variance) -- applied for LR and Mamba; tree models use unscaled data
3. **Train/Test Split:** 80/20 stratified by MORTSTAT (`random_state=42`)
   - Training set: N=6,006
   - Test set: N=1,501

---

## 2. Evidence Extraction Sheet (`evidence_extraction.csv`)

### Purpose

Structured data extraction from 38 peer-reviewed papers (2022-2026) for the systematic review component. Each row represents one study.

### Key Column Groups

| Group | Columns | Description |
|-------|---------|-------------|
| **Study Info** | title, year, journal, doi, country, Citation | Bibliographic details |
| **Dataset** | Dataset Type, Dataset Name, Data Collection Period, Sample Size Total, Train N, Test N | Data characteristics |
| **Clinical** | T2D Definition, Follow-up Duration, Prediction Task Category, Specific Outcome, Outcome Type | Clinical context |
| **Modeling** | Model Type, Hyperparameters Reported, Feature Modalities, Temporal Modeling Approach | ML methodology |
| **Validation** | Internal Validation Method, External Validation Performed/Dataset, Temporal Validation | Validation approaches |
| **Calibration** | Calibration Performed, Calibration Metrics, Calibration Methods | Model calibration |
| **Explainability** | Explainability Provided, Scope, XAI Methods Used, Validity Tests | Interpretability |
| **Fairness** | Fairness Audits Performed, Fairness Metrics, Subgroups Evaluated | Bias assessment |
| **Cost** | Cost/Economic Outcomes Modeled, Type of Cost Model, Economic Outcomes Reported | Health economics |
| **Governance** | Governance Documentation Reported, Type, EU AI Act Elements, FDA PCCP Elements | Regulatory |
| **Other** | Key Limitations, Notes, Filename | Additional context |

### Summary Statistics Across 38 Studies

| Attribute | Distribution |
|-----------|-------------|
| **Countries** | China 45%, USA 15%, Iran 10%, Korea 8%, Other 22% |
| **Sample Sizes** | Range: 320 - 13.5M, Median: 8,240 |
| **Prediction Tasks** | Onset 40%, Complications 35%, Mortality 10%, Cost 10%, Other 5% |
| **Top Models** | XGBoost 60%, RF 53%, LR 47%, DL 37%, LightGBM 32%, SVM 24% |
| **SHAP Usage** | 71% of studies that provide explainability |
| **Fairness Audits** | 16% (6 of 38 studies) |
| **External Validation** | 29% (11 of 38 studies) |
| **Calibration** | 26% (10 of 38 studies) |
| **Governance** | 11% (4 of 38 studies) |
