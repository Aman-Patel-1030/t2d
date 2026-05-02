# Medical Rationale for Feature Selection
*Type 2 Diabetes (T2D) In-Hospital Mortality Prediction*

To align with clinical domain knowledge and address the professor's feedback, the following 29 features were selected based on their established relevance to T2D complications and acute mortality in the ICU.

## 1. Metabolic & Glycemic Control (The "T2D Core")
*   **Glucose**: Direct measure of glycemic state. Fluctuations (Stress Hyperglycemia) are highly predictive of poor outcomes in T2D.
*   **Insulin & Insulin Rate**: Indicators of therapeutic intensity. Higher exogenous insulin requirements often correlate with higher physiological stress.
*   **HbA1c (Static)**: Reflects long-term glycemic control prior to admission (captured where available).

## 2. Acute Organ Dysfunction (Complications)
*   **Creatinine & BUN**: Essential for monitoring **Diabetic Nephropathy** and Acute Kidney Injury (AKI).
*   **Lactate**: A key marker of tissue hypoxia and sepsis. Elevated lactate is one of the strongest independent predictors of mortality in T2D patients in the ICU.
*   **pH**: Used to detect **Diabetic Ketoacidosis (DKA)** or Hyperosmolar Hyperglycemic State (HHS).

## 3. Hemodynamic Stability
*   **SBP, DBP, Mean BP**: Monitoring for cardiovascular collapse or shock.
*   **Vasopressor Rate**: A "proxy" for shock severity. Patients requiring escalating doses of norepinephrine have a significantly higher mortality risk.
*   **Heart Rate**: Indicator of autonomic nervous system response and cardiac stress.

## 4. Neurological & Respiratory Status
*   **GCS (Eye, Verbal, Motor)**: Tracks neurological decline, often secondary to metabolic encephalopathy or stroke in T2D patients.
*   **SpO2 & FiO2**: Monitoring respiratory failure and the "Oxygenation Index" (SpO2/FiO2 ratio), crucial for detecting ARDS or pulmonary complications.

## 5. Comorbidities (The "T2D Cluster")
We include binary indicators for conditions that form the "lethal triad" with T2D:
*   **Congestive Heart Failure (CHF)**
*   **Atrial Fibrillation (AFib)**
*   **Chronic Kidney Disease (CKD)**
*   **COPD**
*   **Liver Disease**

## 6. Fluid Balance
*   **Urine Output**: The earliest indicator of renal perfusion and systemic stability.

---
**Summary**: By moving from 12 to 29 features, the model now captures the **multi-organ nature** of T2D mortality, focusing on the transition from metabolic derangement to systemic collapse.
