# Intelligent System for Early Prediction of ICU-Acquired Sepsis-3

An end-to-end, leak-free clinical machine learning pipeline and standalone inference engine for the **dynamic hourly early prediction of ICU-acquired Sepsis-3** using structured electronic health records from **MIMIC-IV v3.1**.

---

## Project Overview

Sepsis is defined as life-threatening organ dysfunction caused by a dysregulated host response to infection (*Singer et al., JAMA 2016*). Traditional ICU bedside scores (`SOFA`, `qSOFA`, `SIRS`) either show weak discrimination for impending deterioration or generate excessive alarm fatigue.

This project designs, audits, and validates a real-time hourly Early Warning System (EWS) that predicts **new-onset ICU-acquired Sepsis-3** within the next **6, 12, and 24 hours**, engineered under strict causal constraints (zero future lookahead, patient-level stratified splitting, and full PhysioNet DUA compliance).

### Key Scientific & Engineering Highlights
* **Gold-Standard Sepsis-3 Labeling (`MIMIC-IV v3.1`):** Full hourly rolling 24-hour SOFA computation (arterial `PaO2/FiO2` with specimen filtering, `No Response-ETT` GCS handling, net urine output subtracting GU irrigant, and standardized vasopressor infusions) paired with exact Seymour et al. (`[-24h, +72h]`) suspected infection events across `65,354` first adult ICU stays.
* **Signed-SHAP Label Audit & PhysioNet-Style Refinement:** Audited feature attributions to identify and resolve an absolute-`SOFA >= 2` censoring artifact (`Baseline SOFA AUROC = 0.4835`), refining the target to **acute $\Delta\text{SOFA}_{24\text{h}} \ge 2$** (`Baseline SOFA AUROC = 0.5451`; in-hospital mortality `18.3%` vs. `5.3%`).
* **Rich Causal Feature Engineering (`156` V2 Features):** Integrates vitals, routine & extended blood labs (`Anion Gap`, `RDW`, `Electrolytes`, `Hemoglobin`, `Albumin`), standardized vasopressor Norepinephrine-Equivalent dose (`NEE`), hourly `CRRT`, respiratory indices (`SpO2/FiO2`, `ROX`), deviation from each patient's own initial 6-hour baseline, multi-scale rolling trajectories (`6h/12h/24h`), measurement recency, and static ICU admission context.
* **Strong Generalization & Calibrated Ensemble (`n = 10,341` Hold-Out Test Stays):** **XGBoost** achieved **Hour AUROC `0.7969` (`95% CI: 0.7836–0.8092`)** and **Patient AUROC `0.8024` (`0.7863–0.8159`)**, while the **Calibrated Log-Odds Ensemble (`XGBoost + CatBoost`)** achieved **Patient AUROC `0.8025` (`0.7858–0.8162`)** and **Patient AUPRC `0.2899` (`0.2615–0.3234`)**, substantially outperforming `SOFA` (`0.5451`), `qSOFA` (`0.5582`), and `SIRS` (`0.5958`).
* **Verified Zero-Leakage Physiology (`SOFA` Ablation):** Dropping all `13` `SOFA`/`qSOFA` features retained **LightGBM Hour AUROC `0.7851`** (vs. `0.7854` full), confirming reliance on primary organ-support and metabolic deterioration rather than label-definition artifacts.
* **Hospital-Scale Blind Validation (`n = 100`, `1,000`, `10,000` Unseen Stays):** Standalone inference (`sepsis_inference.py`) scored **`10,000` unseen ICU stays (`488,324` hours)** in **`1.964 s` (`0.20 ms/patient`)**, detecting **`87.3%`** (`700/802`) of sepsis cases in Balanced mode and **`91.8%`** (`736/802`) in High-Sensitivity mode (median lead time **`18.0–18.5h`**).

---

## Cohort Selection & Leak-Free Split (`65% / 10% / 25%`)

Patients with admission/early Sepsis-3 ($\le 6\text{h}$), ICU stay $< 6\text{h}$, or acute $\Delta\text{SOFA}$ onset $\le 6\text{h}$ were excluded prior to landmark hour `6` to separate **true early prediction** from **detection of pre-existing sepsis**. All features use strictly causal forward-fill (`6h` vitals, `24h` labs), pre-onset event truncation, and **patient-level stratified splitting (`65% / 10% / 25%`)**.

![Cohort Selection Funnel](figures/fig1_cohort_funnel.png)

### Cohort Baseline Characteristics (`Table 1`)

| Characteristic | Overall (`n = 41,362`) | ICU-Acquired Sepsis-3 (`n = 3,314`) | Non-Sepsis Controls (`n = 38,048`) |
| :--- | :---: | :---: | :---: |
| Age at admission, years (median [IQR]) | 65.0 [53.0–76.0] | 66.0 [55.0–77.0] | 65.0 [53.0–76.0] |
| Male sex, n (%) | 23,332 (56.4%) | 1,913 (57.7%) | 21,419 (56.3%) |
| Admission weight, kg (median [IQR]) | 78.6 [66.2–93.0] | 80.0 [66.9–94.7] | 78.6 [66.2–92.9] |
| Standard ICU care unit, n (%) | 36,534 (88.3%) | 2,911 (87.8%) | 33,623 (88.4%) |
| ICU LOS, days (median [IQR]) | 1.68 [1.02–3.03] | 7.80 [4.00–14.16] | 1.53 [0.98–2.65] |
| Peak 24h SOFA in ICU (median [IQR]) | 3.0 [1.0–5.0] | 7.0 [5.0–9.0] | 3.0 [1.0–5.0] |
| Mechanical ventilation in ICU, n (%) | 16,711 (40.4%) | 2,585 (78.0%) | 14,126 (37.1%) |
| Vasopressor infusion in ICU, n (%) | 9,675 (23.4%) | 1,566 (47.3%) | 8,109 (21.3%) |
| CRRT in ICU, n (%) | 306 (0.7%) | 218 (6.6%) | 88 (0.2%) |
| Approx. ICU mortality, n (%) | 1,693 (4.1%) | 437 (13.2%) | 1,256 (3.3%) |
| In-hospital mortality, n (%) | 2,606 (6.3%) | 606 (18.3%) | 2,000 (5.3%) |

---

## Hold-Out Test Performance (`Next 12h Prediction`, `n = 10,341` Stays)

All `95%` confidence intervals were computed via **patient-clustered bootstrapping** on the hold-out test set (`10,341` stays; `8,367 / 505,668` positive hours, prevalence `1.65%`).

| Model | Hour AUROC (95% CI) | Hour AUPRC (95% CI) | Patient AUROC (95% CI) | Patient AUPRC (95% CI) | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline: SOFA (24h) | 0.5451 (0.5269–0.5619) | 0.0209 (0.0192–0.0233) | 0.5739 (0.5525–0.5971) | 0.1216 (0.1085–0.1397) | — |
| Baseline: qSOFA | 0.5582 (0.5461–0.5726) | 0.0193 (0.0176–0.0210) | 0.5006 (0.4807–0.5211) | 0.0815 (0.0752–0.0882) | — |
| Baseline: SIRS | 0.5958 (0.5771–0.6109) | 0.0226 (0.0204–0.0248) | 0.5707 (0.5528–0.5907) | 0.1023 (0.0931–0.1124) | — |
| Logistic Regression | 0.7688 (0.7558–0.7852) | 0.0516 (0.0453–0.0604) | 0.7743 (0.7570–0.7904) | 0.2361 (0.2141–0.2623) | 0.01607 |
| LightGBM | 0.7854 (0.7730–0.7975) | 0.0560 (0.0493–0.0634) | 0.7933 (0.7773–0.8073) | 0.2822 (0.2544–0.3133) | 0.01593 |
| CatBoost | 0.7838 (0.7701–0.7978) | 0.0562 (0.0508–0.0654) | 0.7889 (0.7698–0.8038) | 0.2754 (0.2481–0.3085) | 0.01596 |
| **XGBoost** | **0.7969 (0.7836–0.8092)** | **0.0610 (0.0538–0.0692)** | 0.8024 (0.7863–0.8159) | 0.2848 (0.2572–0.3161) | **0.01591** |
| **Calibrated Ensemble** | 0.7957 (0.7823–0.8081) | 0.0606 (0.0538–0.0695) | **0.8025 (0.7858–0.8162)** | **0.2899 (0.2615–0.3234)** | 0.01594 |

### Clinical Operating Tiers (`Calibrated Ensemble`, Tuned on Validation Set)

| Operating Tier | Risk Threshold | Timely 24h Sensitivity | Stay Specificity | PPV | NPV | Non-Sepsis Alert Hours | Median Lead Time (IQR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| High Precision (`~70%` Val Sens) | `0.0295` | 75.2% | 65.5% | 16.0% | 96.8% | 13.11% | 18.0h (`8.0–24.0h`) |
| **Balanced (`~80%` Val Sens)** | **`0.0191`** | **87.5%** | **47.1%** | **12.6%** | **97.7%** | **21.62%** | **18.0h (`8.0–24.0h`)** |
| High Sensitivity (`~90%` Val Sens) | `0.0146` | 92.0% | 32.7% | 10.6% | 97.9% | 28.66% | 18.2h (`8.8–24.0h`) |

### Multi-Horizon & Sensitivity Checks
* **Multi-Horizon LightGBM (Hour AUROC vs. SOFA):** `6h`: **`0.7955`** vs. `0.5523` | `12h`: **`0.7854`** vs. `0.5451` | `24h`: **`0.7901`** vs. `0.5376`.
* **Fixed 6-Hour Landmark (`[0–6h]` features only):** LightGBM AUROC **`0.7359`** (`onset > 6h`) and **`0.7335`** (`onset > 12h`, strict 6h gap) vs. `SOFA at 6h` (`0.5441` / `0.5395`).
* **Standard ICUs Only (Hold-Out Test):** XGBoost Hour AUROC **`0.7888`** (`AUPRC = 0.0614`) and Calibrated Ensemble **`0.7878`** (`AUPRC = 0.0611`) vs. SOFA `0.5364`.
* **SOFA-Feature Ablation:** Dropping all `13` `SOFA`/`qSOFA` features retained LightGBM Hour AUROC **`0.7851`** (`AUPRC = 0.0547`).

---

## Visual Diagnostics

### Discrimination (`ROC` & `Precision-Recall`)
![ROC and PR Curves](figures/fig2_roc_pr_curves.png)

### Calibration, Clinical Alarm Burden & Decision Curve Analysis (`Net Benefit`)
![Calibration, Alarm Burden, and Decision Curve Analysis](figures/fig3_calibration_alarms_dca.png)

### Early Warning Lead-Time Distribution
![Lead-Time Distribution](figures/fig4_lead_time_distribution.png)

### Explainability (`Exact TreeSHAP`)
Top predictors reflect clinically coherent respiratory, renal, inflammatory, and metabolic deterioration (`FiO2`, `SpO2/FiO2` ratio, `PEEP`, 24h/6h urine output, mechanical ventilation, 6h max temperature, `SIRS`, `ROX` index, `RDW`, 12h $\Delta\text{SOFA}$, `GCS`, and `Anion Gap`).

![TreeSHAP Interpretability](figures/fig5_shap_interpretability.png)

### Subgroup Robustness & Fairness Audit
Consistent superiority over `SOFA` across sex (`Male: 0.8072`, `Female: 0.7829`), age (`18–49y: 0.8278` to `>=80y: 0.7490`), and every ICU care unit (`CCU: 0.7641`, `CVICU: 0.7850`, `MICU: 0.7846`, `SICU: 0.8019`, `Neuro/Other: 0.8201`).

![Subgroup Robustness](figures/fig6_subgroup_robustness.png)

---

## Standalone Inference Engine & Blind Scaling Validation (`n = 100`, `1,000`, `10,000`)

To verify end-to-end deployment readiness and statistical stability across cohort sizes, `SepsisEarlyWarningEngineV2` (`sepsis_inference.py`) was evaluated in `10_blind_inference_validation.ipynb` on three strictly blind random batches (`n = 100`, `1,000`, and `10,000` unseen hold-out stays) with all ground-truth labels stripped prior to inference (`0.20 ms/patient` throughput at `n = 10,000`; `1.964 s` total for `488,324` hours).

| Evaluation Batch | Model / Operating Tier | Hour AUROC | Patient AUROC | Timely 24h Sensitivity | Non-Sepsis Alert Hours | Median Lead Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Blind (`n = 100`, `12` pos) | Calibrated Ensemble (Balanced) | 0.7611 | 0.7415 | 83.3% (`10/12`) | 22.36% | 13.5h |
| Blind (`n = 1,000`, `84` pos) | Calibrated Ensemble (Balanced) | 0.8220 | 0.8317 | 92.9% (`78/84`) | 22.58% | 18.1h |
| **Blind (`n = 10,000`, `802` pos)** | **Calibrated Ensemble (Balanced)** | **0.7944** | **0.8012** | **87.3% (`700/802`)** | **21.64%** | **18.0h** |
| **Blind (`n = 10,000`, `802` pos)** | **Calibrated Ensemble (High Sens)** | **0.7944** | **0.8012** | **91.8% (`736/802`)** | **28.65%** | **18.5h** |
| Full Hold-Out (`n = 10,341`, `829` pos) | Calibrated Ensemble (Balanced) | 0.7957 | 0.8025 | 87.5% (`725/829`) | 21.62% | 18.0h |
| Full Hold-Out (`n = 10,341`, `829` pos) | Baseline: SOFA (24h) | 0.5451 | 0.5739 | 69.0% (`SOFA >= 2`) | 59.94% | 23.0h |

![Blind Inference Scaling Convergence](figures/fig7_blind_scaling_convergence.png)

---

## Repository Structure

```text
MIMIC_Sepsis/
├── 1_explore.ipynb                       # Dataset audit & SHA256SUMS verification (33/33 files)
├── 2_cohort_and_items.ipynb              # Adult ICU cohort funnel & MIMIC-IV v3.1 itemid lookup
├── 3_extract_sepsis3_support.ipynb       # Vasopressor infusions, net urine output & route audit
├── 4_extract_events.ipynb                # Chunked Parquet streaming of labevents (158M) & chartevents (433M)
├── 5_suspected_infection_and_procs.ipynb # Ventilation/RRT procedures, systemic antibiotics & cultures
├── 6_sepsis3_labeling.ipynb              # Full hourly 24h SOFA scoring & baseline Sepsis-3 labeling
├── 6b_refine_icu_acquired_sepsis3.ipynb  # Acute ΔSOFA_24h >= 2 refinement & SOFA-curve audit
├── 7_build_prediction_dataset.ipynb      # Base causal hourly feature grid & 6h landmark dataset
├── 7b_build_enriched_features_v2.ipynb   # V2 enrichment: 10 routine blood labs, vasopressor NEE, CRRT & context
├── 8_train_and_evaluate.ipynb            # 65/10/25 split, LR/LGBM/XGB/CatBoost/Ensemble, TreeSHAP & ablation
├── 9_figures_and_reporting.ipynb         # Tables 1–3 (clustered 95% CIs), DCA & 6 publication-ready figures
├── 10_blind_inference_validation.ipynb   # Blind inference validation across n=100, 1,000, and 10,000 stays
├── sepsis_inference.py                   # Unified V2 causal feature engineering, scoring & TreeSHAP module
├── figures/                              # 300 DPI aggregate figures (safe for public distribution)
├── reports/                              # Aggregate summary tables (CSV, safe for public distribution)
├── requirements.txt                      # Reproducible Python environment specification
└── .gitignore                            # Strict exclusion of all MIMIC-IV raw & patient-level files
```

---

## Limitations & Future Work
* **Single-Center Retrospective Validation:** Developed on Beth Israel Deaconess Medical Center (`MIMIC-IV v3.1`); external multi-center validation (e.g., `eICU-CRD` or `HiRID`) and local threshold recalibration are required prior to clinical deployment.
* **Multi-Modal Extensions:** Incorporating emergency department trajectories (`MIMIC-IV-ED`), unstructured clinical notes (`MIMIC-IV-Note`), and deep sequence architectures (`GRU` / Temporal Attention) could further capture subtle early physiological signals.

---

## Data Access & Ethics
This study uses the **MIMIC-IV v3.1** database (*Johnson et al.*, PhysioNet). Access requires completion of CITI *Data or Specimens Only Research* training and signing the PhysioNet Credentialed Health Data Use Agreement (DUA). **No raw, derived, or single-patient MIMIC-IV data are included in this repository.**