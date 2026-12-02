# Predicting 30-Day Readmission to Prioritize Diabetes Follow-Up Care

A machine-learning project that predicts 30-day hospital readmission risk for patients with diabetes and evaluates whether predicted risk scores can help prioritize limited post-discharge follow-up resources.

## Project Overview

Hospitals have limited staff, time, and funding for post-discharge care, so the same level of follow-up cannot always be provided after every discharge. This project treats 30-day readmission as a prediction and prioritization problem.

The goal is not to diagnose patients or replace clinical judgment. Instead, the model ranks eligible hospital encounters by predicted readmission risk so that limited services—such as follow-up calls, medication reviews, appointment reminders, or other care-coordination support—could be prioritized toward higher-risk discharges.

The project compares:

1. Majority-class baseline
2. Logistic regression
3. Random forest
4. XGBoost

XGBoost was selected using validation-set performance and evaluated once on a held-out test set containing patients not seen during training.

## Dataset

This project uses the **Diabetes 130-US Hospitals for Years 1999–2008** dataset from the UCI Machine Learning Repository.

| Property            | Description                                                        |
| ------------------- | ------------------------------------------------------------------ |
| Source              | UCI Machine Learning Repository                                    |
| Time period         | 1999–2008                                                          |
| Original size       | 101,766 hospital encounters                                        |
| Unit of observation | Hospital encounter                                                 |
| Original target     | Readmitted in fewer than 30 days, after 30 days, or not readmitted |
| Project target      | Readmitted within 30 days vs. not readmitted within 30 days        |

The dataset contains patient demographics, admission information, diagnoses, previous healthcare utilization, laboratory testing, medications, procedures, and other hospitalization characteristics.

### Target Definition

The original readmission outcome was converted into a binary target:

- **1:** readmitted in fewer than 30 days (`<30`)
- **0:** readmitted after 30 days (`>30`) or not readmitted (`NO`)

Since early readmission is relatively uncommon, accuracy is not treated as the primary measure of model quality.

## Cohort Construction

Encounters with discharge dispositions indicating hospice care or death were excluded because those encounters are not appropriate candidates for future 30-day readmission prediction.

After eligibility filtering:

- **99,343 eligible encounters**
- **69,990 unique patients**

All eligible encounters were retained in the primary analysis because follow-up decisions occur after individual discharges and patients may have multiple hospital encounters.

## Data Splitting

Data were split by **patient rather than encounter** using a fixed random seed.

| Split      | Encounters | Patients | 30-day readmission rate |
| ---------- | ---------: | -------: | ----------------------: |
| Training   |     69,519 |   48,993 |                  11.39% |
| Validation |     14,911 |   10,498 |                  11.67% |
| Test       |     14,913 |   10,499 |                  11.12% |

There was **zero patient overlap** between training, validation, and test partitions.

This prevents encounters from the same patient from appearing in multiple partitions and reduces leakage when estimating performance on previously unseen patients.

## Features and Preprocessing

Identifiers and outcome variables are excluded from predictive features:

- `encounter_id`
- `patient_nbr`
- `readmitted`
- `readmitted_30d`

`weight` is also removed because approximately 97% of its values are missing.

The three diagnosis variables (`diag_1`, `diag_2`, and `diag_3`) are grouped into broader ICD-9 diagnostic categories to reduce sparsity.

After deterministic feature engineering, the model uses **46 predictor fields**:

- **38 categorical**
- **8 numerical**

Categorical preprocessing includes missing-value handling and one-hot encoding, including grouping of infrequent categories. Numerical preprocessing uses median imputation and standardization.

Learned preprocessing steps are fitted using the **training set only** and are stored together with each model in a scikit-learn pipeline.

### Feature Availability

The intended prediction time is hospital discharge. Predictors include:

| Feature group         | Examples                                                                      |
| --------------------- | ----------------------------------------------------------------------------- |
| Demographics          | `race`, `gender`, `age`                                                       |
| Admission information | `admission_type_id`, `admission_source_id`                                    |
| Prior utilization     | `number_outpatient`, `number_emergency`, `number_inpatient`                   |
| Hospital stay         | `time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications` |
| Diagnoses             | `diag_1`, `diag_2`, `diag_3`                                                  |
| Laboratory results    | `max_glu_serum`, `A1Cresult`                                                  |
| Diabetes medications  | `metformin`, `insulin`, and other medication fields                           |
| Treatment changes     | `change`, `diabetesMed`                                                       |
| Discharge information | `discharge_disposition_id`                                                    |

A practical deployment would need to verify that every feature—particularly finalized diagnosis information—is available at the exact time a prediction is generated.

## Models

| Model                   | Purpose                                                       |
| ----------------------- | ------------------------------------------------------------- |
| Majority-class baseline | Demonstrate the limitations of accuracy under class imbalance |
| Logistic regression     | Interpretable linear baseline                                 |
| Random forest           | Capture nonlinear relationships and feature interactions      |
| XGBoost                 | Gradient-boosted ensemble for advanced risk ranking           |

Class imbalance is addressed using balanced class weights for logistic regression and random forest and `scale_pos_weight` for XGBoost.

## Validation Results

Models were selected using the validation set only.

| Model               | Accuracy | Precision |     Recall |     PR-AUC |    ROC-AUC | Top-20% Capture | Top-20% Lift |      Brier |
| ------------------- | -------: | --------: | ---------: | ---------: | ---------: | --------------: | -----------: | ---------: |
| Majority baseline   |   0.8833 |    0.0000 |     0.0000 |     0.1167 |     0.5000 |               — |            — |          — |
| Logistic regression |   0.6735 |    0.1925 |     0.5626 |     0.2263 |     0.6696 |          38.45% |        1.92× |     0.2256 |
| Random forest       |   0.8822 |    0.4141 |     0.0236 |     0.2192 |     0.6659 |          38.62% |        1.93× | **0.1101** |
| **XGBoost**         |   0.6662 |    0.1906 | **0.5730** | **0.2449** | **0.6778** |      **39.71%** |    **1.99×** |     0.2168 |

The majority-class baseline achieved high accuracy while detecting **zero** early readmissions, demonstrating why accuracy alone is misleading for this imbalanced problem.

XGBoost was selected as the final model because it provided the strongest overall ranking performance, including the highest validation PR-AUC, ROC-AUC, recall, and top-20% capture.

Random forest produced the lowest Brier score, indicating better raw probability calibration, while XGBoost's primary strength was relative risk ranking.

## Final Held-Out Test Results

The selected XGBoost pipeline was locked after validation and evaluated once on the untouched test set.

The test set contained:

- **14,913 encounters**
- **10,499 unique patients**
- **1,658 observed 30-day readmissions**
- **11.12% readmission prevalence**

### Classification Performance

| Metric      | Test result |
| ----------- | ----------: |
| Accuracy    |      0.6632 |
| Precision   |      0.1795 |
| Recall      |  **0.5682** |
| PR-AUC      |  **0.2245** |
| ROC-AUC     |  **0.6731** |
| Brier score |      0.2174 |

At the default 0.5 threshold, the confusion matrix was:

|                 | Predicted negative | Predicted positive |
| --------------- | -----------------: | -----------------: |
| Actual negative |              8,949 |              4,306 |
| Actual positive |                716 |                942 |

The model detected **942 of 1,658** observed early readmissions at this threshold.

## Capacity-Based Prioritization

The primary operational evaluation ranks eligible discharge encounters from highest to lowest predicted risk and measures how many observed readmissions fall within the highest-risk portion of the ranking.

| Follow-up capacity | Encounters selected | Readmissions captured | Capture rate | Precision | Lift over random |
| ------------------ | ------------------: | --------------------: | -----------: | --------: | ---------------: |
| Top 10%            |               1,491 |                   397 |   **23.94%** |    26.63% |        **2.39×** |
| Top 20%            |               2,982 |                   632 |   **38.12%** |    21.19% |        **1.91×** |

The predefined project success criterion required the top 20% of ranked encounters to capture at least **30% of observed 30-day readmissions**, corresponding to at least **1.5× lift over random selection**.

The held-out test result exceeded both thresholds:

- **38.12% capture**
- **1.91× lift**

## Patient-Level Bootstrap Confidence Intervals

Since patients may contribute multiple correlated encounters, uncertainty was estimated using **1,000 patient-level bootstrap samples** rather than resampling individual encounters independently.

| Metric          | Test estimate | 95% patient-level bootstrap CI |
| --------------- | ------------: | -----------------------------: |
| PR-AUC          |        0.2245 |              **0.2014–0.2501** |
| ROC-AUC         |        0.6731 |              **0.6571–0.6887** |
| Top-20% capture |        38.12% |              **35.72%–40.72%** |
| Top-20% lift    |         1.91× |                **1.79×–2.04×** |

The lower confidence bounds for both top-20% capture and lift remained above the project's predefined success thresholds.

## Demographic Subgroup Analysis

Performance was examined by age, race, and gender on the held-out test set.

### Gender

| Gender | Encounters | Readmissions | Precision |     Recall | PR-AUC | ROC-AUC |
| ------ | ---------: | -----------: | --------: | ---------: | -----: | ------: |
| Female |      8,079 |          889 |    0.1841 | **0.6209** | 0.2354 |  0.6937 |
| Male   |      6,834 |          769 |    0.1733 | **0.5072** | 0.2140 |  0.6502 |

Observed readmission prevalence was similar for female and male encounters, but recall differed by approximately **11.4 percentage points**.

Patient-level bootstrap analysis estimated the female-minus-male recall difference at:

**11.64 percentage points, 95% CI 5.93–16.80 percentage points.**

This indicates a persistent performance disparity at the fixed 0.5 threshold. The analysis does not establish the cause of the disparity and should not be interpreted as proof of a specific form of bias.

### Race and Age

Performance also varied across race and age groups. Several groups contained relatively few positive readmission events, so their metrics are less stable and should be interpreted cautiously.

For example, the test set contained only:

- 9 readmissions among Asian encounters
- 31 among Hispanic encounters
- 22 among encounters categorized as Other race
- 1 readmission among ages 0–10
- 3 among ages 10–20

The project therefore reports these subgroup results descriptively rather than drawing strong conclusions from small samples.

## First-Recorded-Encounter Sensitivity Analysis

The primary analysis retains repeated encounters because follow-up decisions occur at each discharge.

As a sensitivity analysis, the model was evaluated after retaining exactly one encounter for each of the **10,499 test patients**.

The dataset does not provide an explicit encounter-date variable. Therefore, the lowest `encounter_id` was used as a **proxy for the first recorded encounter**, which is an important limitation of this analysis.

| Metric                 |  Main test | One encounter per patient |
| ---------------------- | ---------: | ------------------------: |
| Readmission prevalence |     11.12% |                     8.87% |
| Accuracy               |     0.6632 |                    0.7737 |
| Precision              |     0.1795 |                    0.1650 |
| Recall                 |     0.5682 |                    0.3824 |
| PR-AUC                 |     0.2245 |                    0.1810 |
| ROC-AUC                |     0.6731 |                    0.6579 |
| Top-10% capture        |     23.94% |                    22.88% |
| Top-20% capture        | **38.12%** |                **37.49%** |
| Top-20% lift           |  **1.91×** |                 **1.87×** |
| Brier score            |     0.2174 |                    0.1851 |

Although threshold-based recall and PR-AUC decreased, the main capacity-based result was highly similar: top-20% capture decreased by only **0.63 percentage points**.

The sensitivity cohort still exceeded the project's predefined success criterion with **37.49% capture and 1.87× lift**.

## Interpretation

The final model demonstrates **moderate discrimination but useful risk ranking**.

Its strongest result is not ordinary classification accuracy. Instead, the model concentrates a disproportionate share of observed early readmissions near the top of its risk ranking.

On unseen test patients, following up with the highest-risk 20% of eligible discharge encounters would have included approximately **38% of observed 30-day readmissions**, nearly **1.9 times the capture expected from random selection**.

The model should therefore be interpreted as a historical demonstration of risk prioritization rather than a clinical diagnostic system.

## Limitations and Responsible Use

Important limitations include:

- **Historical data:** records were collected from 1999–2008, and healthcare practice has changed substantially.
- **Moderate discrimination:** ROC-AUC was 0.6731 and PR-AUC was 0.2245 on the held-out test set.
- **Probability calibration:** XGBoost ranked encounters better than competing models but did not provide the best-calibrated raw probabilities. Risk scores should not automatically be interpreted as literal individual probabilities.
- **Demographic disparities:** recall differed between female and male encounters, and performance varied across other demographic groups.
- **Small subgroup samples:** several age and race groups contained few positive events.
- **Missing and inconsistent data:** the source dataset contains substantial missingness in several fields.
- **Encounter chronology:** the first-recorded-encounter sensitivity analysis uses the minimum `encounter_id` as a proxy because an explicit encounter date is unavailable.
- **Observational data:** the model identifies predictive associations and does not establish causal relationships.
- **Prediction coverage:** recorded readmission outcomes may not capture every hospitalization occurring outside the represented systems.
- **Clinical use:** no patient should be denied care or receive a clinical decision solely because of this model's output.

This project is an educational evaluation on historical data and is **not intended for current clinical deployment**.

## Repository Structure

```text
diabetes-readmission-risk/
├── notebooks/
│   ├── data_inspection.py
│   └── eda.py
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── split_data.py
│   ├── preprocessing.py
│   ├── evaluation.py
│   ├── train.py
│   ├── evaluate.py
│   ├── subgroup_analysis.py
│   ├── bootstrap.py
│   └── sensitivity_analysis.py
├── .gitignore
├── README.md
└── requirements.txt
```

Raw/processed datasets, trained models, and generated outputs are intentionally excluded from Git.

## Reproducing the Project

### 1. Clone the repository

```bash
git clone https://github.com/karla0311/diabetes-readmission-risk.git
cd diabetes-readmission-risk
```

### 2. Create a virtual environment

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS, XGBoost may also require the OpenMP runtime:

```bash
brew install libomp
```

### 4. Download the dataset and construct the eligible cohort

```bash
python src/data.py
```

### 5. Create patient-level train/validation/test splits

```bash
python src/split_data.py
```

### 6. Optionally verify preprocessing

```bash
python src/preprocessing.py
```

### 7. Train and compare models

```bash
python src/train.py
```

This trains the majority-class baseline, logistic regression, random forest, and XGBoost; evaluates them on the validation set; and saves the fitted pipelines locally.

### 8. Run the final held-out test evaluation

```bash
python src/evaluate.py
```

### 9. Run demographic subgroup analysis

```bash
python src/subgroup_analysis.py
```

### 10. Estimate patient-level bootstrap confidence intervals

```bash
python src/bootstrap.py
```

The final configuration uses **1,000 patient-level bootstrap samples**.

### 11. Run the first-recorded-encounter sensitivity analysis

```bash
python src/sensitivity_analysis.py
```

Generated datasets, trained models, plots, and metric files are stored locally in ignored directories and are not committed to the repository.

## Team

- Karla Nguyen
- Anishka Chauhan

## References

Clore, J., et al. (2014). _Diabetes 130-US Hospitals for Years 1999–2008_. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J

Strack, B., et al. (2014). _Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records_. BioMed Research International, 2014, Article 781670. https://doi.org/10.1155/2014/781670
