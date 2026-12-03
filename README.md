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

Each partition has one role: **training** fits models, **validation** is used for model selection, calibration, and choosing risk cutoffs, and **test** is used only for the final evaluation.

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

### Hyperparameter Tuning

Hyperparameters were tuned with `RandomizedSearchCV` on the **training set only**, using 3-fold `GroupKFold` cross-validation grouped by patient and PR-AUC as the selection metric. Preprocessing is inside each pipeline, so it was refitted within every fold.

| Model               | Selected hyperparameters                                                                                                     |
| ------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| Logistic regression | `C = 0.043`                                                                                                                  |
| Random forest       | `n_estimators = 300`, `max_depth = 15`, `max_features = 0.5`, `min_samples_leaf = 20`                                         |
| XGBoost             | `n_estimators = 554`, `max_depth = 5`, `learning_rate = 0.022`, `min_child_weight = 15`, `subsample = 0.84`, `colsample_bytree = 0.61` |

Tuning produced small gains. Random forest benefited most (validation PR-AUC 0.218 → 0.230) because limiting tree depth and leaf size reduced overfitting. Logistic regression was insensitive to `C`, and XGBoost improved only marginally. A wider 50-candidate search confirmed the selected settings. Performance appears limited mainly by the information available in the data rather than by model settings.

## Validation Results

Models were compared using the validation set only. The table below uses the default 0.5 threshold and uncalibrated probabilities. Ranking metrics (PR-AUC, ROC-AUC, capture, lift) do not depend on either choice.

| Model               | Accuracy | Precision |     Recall |     PR-AUC |    ROC-AUC | Top-20% Capture | Top-20% Lift |  Brier |
| ------------------- | -------: | --------: | ---------: | ---------: | ---------: | --------------: | -----------: | -----: |
| Majority baseline   |   0.8833 |    0.0000 |     0.0000 |     0.1167 |     0.5000 |               — |            — |      — |
| Logistic regression |   0.6766 |    0.1947 |     0.5649 |     0.2257 |     0.6702 |          38.33% |        1.92× | 0.2258 |
| Random forest       |   0.7027 |    0.1996 |     0.5144 |     0.2300 |     0.6685 |          38.39% |        1.92× | 0.2026 |
| **XGBoost**         |   0.6735 |    0.1947 | **0.5730** | **0.2460** | **0.6799** |      **39.89%** |    **1.99×** | 0.2151 |

The majority-class baseline achieved high accuracy while detecting **zero** early readmissions, demonstrating why accuracy alone is misleading for this imbalanced problem.

XGBoost was selected as the final model because it provided the strongest overall ranking performance: the highest validation PR-AUC, ROC-AUC, recall, and top-20% capture.

All three models had Brier scores of 0.20–0.23, worse than the approximately 0.103 obtained by predicting the average readmission rate for everyone. Class weighting inflates predicted probabilities, so the raw scores rank patients well but overstate risk. This is corrected by calibration.

## Probability Calibration

The trained XGBoost model was calibrated without retraining (`CalibratedClassifierCV` with a frozen estimator). To evaluate calibration fairly, the validation set was split 50/50 **by patient**: the calibrator was fitted on one half and scored on the other.

| Method                     | Brier score (held-out half of validation) |
| -------------------------- | ----------------------------------------: |
| Uncalibrated               |                                    0.2157 |
| Sigmoid (Platt scaling)    |                                **0.0995** |
| Isotonic regression        |                                    0.0994 |

Both methods performed equivalently. **Sigmoid calibration was selected** because it preserves the exact risk ranking: capacity results are unchanged, and it does not create tied scores at the top-10% and top-20% cutoffs. The final calibrator was refitted on the full validation set.

## Risk Tiers and Decision Threshold

Calibrated probabilities were converted into three operational tiers using cutoffs chosen on the validation set, matching the capacity framing:

| Tier       | Definition                  | Calibrated risk cutoff |
| ---------- | --------------------------- | ---------------------: |
| **High**   | Top 10% of predicted risk   |                ≥ 21.6% |
| **Medium** | Next 10% (80th–90th pct.)   |          16.6% – 21.6% |
| **Low**    | Remaining 80%               |                < 16.6% |

The **decision threshold** for "flagged for follow-up" is the top-20% cutoff (16.6%), which replaces the default 0.5. With calibrated probabilities, a 0.5 threshold would flag almost no one.

These cutoffs were **saved and reused unchanged on the test set**, mirroring how a hospital would set cutoffs once and apply them to new patients.

## Final Held-Out Test Results

The calibrated XGBoost model, its decision threshold, and its risk-tier cutoffs were locked after validation and evaluated once on the untouched test set.

The test set contained:

- **14,913 encounters**
- **10,499 unique patients**
- **1,658 observed 30-day readmissions**
- **11.12% readmission prevalence**

### Classification Performance

Threshold-based metrics use the validation-derived threshold of 16.6% (High + Medium tiers flagged).

| Metric      | Test result |
| ----------- | ----------: |
| Accuracy    |      0.7776 |
| Precision   |      0.2152 |
| Recall      |  **0.3782** |
| PR-AUC      |  **0.2267** |
| ROC-AUC     |  **0.6757** |
| Brier score |  **0.0940** |

The confusion matrix at this threshold was:

|                 | Predicted negative | Predicted positive |
| --------------- | -----------------: | -----------------: |
| Actual negative |             10,969 |              2,286 |
| Actual positive |              1,031 |                627 |

The model flagged **2,913 encounters (19.5%)** and detected **627 of 1,658** observed early readmissions. Roughly 1 in 5 flagged encounters was readmitted, about twice the 11.1% base rate.

Compared with validation, ROC-AUC was nearly unchanged (0.680 → 0.676), indicating that ranking ability generalized to new patients. PR-AUC decreased more (0.246 → 0.227). This is partly expected because validation was used for model selection, and partly because PR-AUC falls when prevalence is lower (11.1% on test vs. 11.7% on validation).

### Probability Calibration on Test

The test Brier score of **0.094** is below the **0.099** obtained by predicting the test readmission rate for every encounter, so the calibrated probabilities carry useful information on unseen patients. Before calibration, XGBoost's Brier score was approximately 0.22.

### Risk Tiers on Test

| Tier       | Share of encounters | Observed readmission rate | Mean predicted risk | Share of all readmissions |
| ---------- | ------------------: | ------------------------: | ------------------: | ------------------------: |
| **High**   |                9.9% |                 **26.0%** |               28.5% |                     23.1% |
| **Medium** |                9.7% |                 **16.9%** |               18.9% |                     14.7% |
| **Low**    |               80.5% |                  **8.6%** |                8.7% |                     62.2% |

The validation cutoffs transferred well: the tiers contained almost exactly 10% / 10% / 80% of test encounters, and High-tier encounters were readmitted at **3.0 times** the rate of Low-tier encounters. Predicted risk slightly overestimated observed rates in the High and Medium tiers (by about 2–2.5 percentage points), consistent with the lower readmission prevalence in the test set.

## Capacity-Based Prioritization

The primary operational evaluation ranks eligible discharge encounters from highest to lowest predicted risk and measures how many observed readmissions fall within the highest-risk portion of the ranking.

| Follow-up capacity | Encounters selected | Readmissions captured | Capture rate | Precision | Lift over random |
| ------------------ | ------------------: | --------------------: | -----------: | --------: | ---------------: |
| Top 10%            |               1,491 |                   386 |   **23.28%** |    25.89% |        **2.33×** |
| Top 20%            |               2,982 |                   638 |   **38.48%** |    21.40% |        **1.92×** |

The predefined project success criterion required the top 20% of ranked encounters to capture at least **30% of observed 30-day readmissions**, corresponding to at least **1.5× lift over random selection**.

The held-out test result exceeded both thresholds:

- **38.48% capture**
- **1.92× lift**

### Capacity Trade-off

The 20% capacity is an assumption about available follow-up resources, not a property of the model. The table below shows what larger capacities would achieve on the test set. It is descriptive only: the operational cutoff was fixed on validation and was not changed based on these results.

| Follow-up capacity | Encounters selected | Readmissions captured | Capture rate | Precision | Lift over random |
| ------------------ | ------------------: | --------------------: | -----------: | --------: | ---------------: |
| Top 10%            |               1,491 |                   386 |       23.28% |    25.89% |            2.33× |
| **Top 20%**        |           **2,982** |               **638** |   **38.48%** |**21.40%** |        **1.92×** |
| Top 30%            |               4,473 |                   856 |       51.63% |    19.14% |            1.72× |
| Top 40%            |               5,965 |                 1,025 |       61.82% |    17.18% |            1.55× |
| Top 50%            |               7,456 |                 1,184 |       71.41% |    15.88% |            1.43× |

Each additional 10% of capacity captures fewer extra readmissions than the last: the 10% → 20% step adds about 15 percentage points of capture, while the 40% → 50% step adds about 10. Reaching a majority of readmissions would require following up with roughly 40% of all discharges, at the cost of lower precision. Because many readmitted encounters resemble non-readmitted ones in this dataset, expanding capacity flags readmissions more slowly than it adds patients.

## Comparison with Logistic Regression

To test whether XGBoost meaningfully outperforms the interpretable baseline, both locked models were scored on the test set and compared using a **paired patient-level bootstrap** (1,000 samples). Each bootstrap sample evaluates both models on the same resampled patients, so the interval describes the difference between them directly. Only ranking metrics are compared, as they do not depend on calibration.

| Metric          | Logistic regression | XGBoost | Difference (XGB − LR) | 95% CI of difference | XGBoost better in |
| --------------- | ------------------: | ------: | --------------------: | -------------------: | ----------------: |
| PR-AUC          |              0.2120 |  0.2267 |           **+0.0147** |   **+0.0085 to +0.0235** |        100% of samples |
| ROC-AUC         |              0.6682 |  0.6757 |           **+0.0075** |   **+0.0017 to +0.0128** |       99.6% of samples |
| Top-10% capture |              23.10% |  23.28% |              +0.18 pp |     −1.01 to +1.58 pp |       62.5% of samples |
| Top-20% capture |              37.39% |  38.48% |              +1.09 pp |     −0.49 to +2.33 pp |       89.2% of samples |

XGBoost's advantage in overall ranking (PR-AUC and ROC-AUC) is statistically reliable, as both intervals exclude zero. At the operational top-10% and top-20% cutoffs, however, the difference is small and not statistically distinguishable from zero.

In practice, **a simpler and more interpretable logistic regression performs nearly as well for the capacity-based task**. Choosing between them is a tradeoff between a modest ranking gain and interpretability.

## Patient-Level Bootstrap Confidence Intervals

Since patients may contribute multiple correlated encounters, uncertainty was estimated using **1,000 patient-level bootstrap samples** rather than resampling individual encounters independently.

| Metric          | Test estimate | 95% patient-level bootstrap CI |
| --------------- | ------------: | -----------------------------: |
| PR-AUC          |        0.2267 |              **0.2036–0.2523** |
| ROC-AUC         |        0.6757 |              **0.6595–0.6912** |
| Top-20% capture |        38.48% |              **36.03%–40.88%** |
| Top-20% lift    |         1.92× |                **1.80×–2.04×** |

The lower confidence bounds for both top-20% capture and lift remained above the project's predefined success thresholds.

## Demographic Subgroup Analysis

Performance was examined by age, race, and gender on the held-out test set. Threshold-based metrics use the validation-derived 16.6% threshold.

### Gender

| Gender | Encounters | Readmissions | Readmission rate | Precision |     Recall | PR-AUC | ROC-AUC |
| ------ | ---------: | -----------: | ---------------: | --------: | ---------: | -----: | ------: |
| Female |      8,079 |          889 |           11.00% |    0.2239 | **0.4218** | 0.2401 |  0.6951 |
| Male   |      6,834 |          769 |           11.25% |    0.2036 | **0.3277** | 0.2126 |  0.6542 |

Observed readmission prevalence was nearly identical for female and male encounters, but the model identified a smaller share of readmitted male encounters, and its ranking was also weaker for male encounters (ROC-AUC 0.654 vs. 0.695).

Patient-level bootstrap analysis estimated the female-minus-male recall difference at:

**9.5 percentage points, 95% CI 3.7–15.2 percentage points.**

Because the interval excludes zero, this is a persistent disparity rather than sampling noise. In a deployment, readmitted male patients would be less likely to receive prioritized follow-up. The analysis does not establish the cause of the disparity and should not be interpreted as proof of a specific form of bias.

### Age

Discrimination declined with age. ROC-AUC was approximately 0.77–0.82 for encounters aged 20–40 but **0.58 for encounters aged 90–100** (400 encounters, 49 readmissions), where recall was only **24.5%**. The model is therefore least able to distinguish risk among the oldest patients.

### Race

Recall was broadly similar for the two largest groups: **43.1%** for African American encounters (295 readmissions) and **37.3%** for Caucasian encounters (1,267 readmissions). Encounters with **missing race** had notably lower recall (**14.7%**, 34 readmissions).

### Small Subgroups

Several groups contained few positive readmission events, so their metrics are unstable and confidence intervals were not estimated for them:

- 9 readmissions among Asian encounters
- 31 among Hispanic encounters
- 22 among encounters categorized as Other race
- 34 among encounters with missing race
- 1 readmission among ages 0–10
- 3 among ages 10–20

These subgroup results are reported descriptively rather than used to draw strong conclusions.

## First-Recorded-Encounter Sensitivity Analysis

The primary analysis retains repeated encounters because follow-up decisions occur at each discharge.

As a sensitivity analysis, the model was evaluated after retaining exactly one encounter for each of the **10,499 test patients**.

The dataset does not provide an explicit encounter-date variable. Therefore, the lowest `encounter_id` was used as a **proxy for the first recorded encounter**, which is an important limitation of this analysis.

| Metric                 |  Main test | One encounter per patient |
| ---------------------- | ---------: | ------------------------: |
| Readmission prevalence |     11.12% |                     8.87% |
| Accuracy               |     0.7776 |                    0.8618 |
| Precision              |     0.2152 |                    0.2174 |
| Recall                 |     0.3782 |                    0.2148 |
| PR-AUC                 |     0.2267 |                    0.1873 |
| ROC-AUC                |     0.6757 |                    0.6643 |
| Top-10% capture        |     23.28% |                    23.63% |
| Top-20% capture        | **38.48%** |                **38.99%** |
| Top-20% lift           |  **1.92×** |                 **1.95×** |
| Brier score            |     0.0940 |                    0.0777 |

The capacity-based result was robust: top-20% capture was **38.99%** with **1.95×** lift, still exceeding the project's predefined success criterion.

Threshold-based recall dropped substantially (37.8% → 21.5%). First recorded encounters receive lower predicted risk on average, so fewer pass the fixed 16.6% threshold, even though they are ranked about as well. Operationally, **"follow up with the top 20%" is more robust than "follow up with everyone above a fixed risk score."** PR-AUC and Brier score are not directly comparable across the two cohorts because their readmission prevalence differs.

## Success Criteria

| Predefined criterion                                                    | Held-out test result                                                  | Met |
| ----------------------------------------------------------------------- | --------------------------------------------------------------------- | :-: |
| Outperform the majority-class baseline on PR-AUC or ranking lift        | PR-AUC 0.227 vs. 0.111                                                 | ✅ |
| Outperform logistic regression on PR-AUC or ranking lift                | PR-AUC +0.015 (95% CI +0.009 to +0.024); lift difference not significant | ✅ |
| Capture ≥ 30% of readmissions in the top 20% (≥ 1.5× lift)              | 38.5% capture, 1.92× lift (CI lower bounds 36.0%, 1.80×)               | ✅ |
| Acceptably calibrated probabilities (calibration plot and Brier score) | Brier 0.094 vs. 0.099 constant-rate reference; tiers within ~2.5 pp     | ✅ |
| Report performance across demographic groups and describe disparities  | Gender recall gap of 9.5 pp (CI 3.7–15.2); age and race results reported | ✅ |

## Interpretation

The final model demonstrates **moderate discrimination but useful risk ranking**.

Its strongest result is not ordinary classification accuracy. Instead, the model concentrates a disproportionate share of observed early readmissions near the top of its risk ranking.

On unseen test patients, following up with the highest-risk 20% of eligible discharge encounters would have included approximately **38% of observed 30-day readmissions**, nearly **1.9 times the capture expected from random selection**. After calibration, the model's risk scores can also be read as approximate probabilities. For example, High-tier encounters were readmitted about 26% of the time.

At the same time, **62% of readmissions occurred in the Low tier**, and the gain over logistic regression at the operational cutoffs was small. Many readmissions are not predictable from the information in this dataset.

The model should therefore be interpreted as a historical demonstration of risk prioritization rather than a clinical diagnostic system.

## Limitations and Responsible Use

Important limitations include:

- **Historical data:** records were collected from 1999–2008, and healthcare practice has changed substantially.
- **Moderate discrimination:** ROC-AUC was 0.676 and PR-AUC was 0.227 on the held-out test set.
- **Most readmissions are not flagged:** 62% of test readmissions fell in the Low tier, so the model cannot replace standard discharge care for low-risk patients.
- **Limited gain over a simpler model:** XGBoost's advantage over logistic regression was statistically reliable for overall ranking but not at the top-10% or top-20% cutoffs.
- **Gender disparity:** recall was 9.5 percentage points lower for male than female encounters (95% CI 3.7–15.2) at the chosen threshold, despite nearly identical readmission rates.
- **Weaker performance for some groups:** discrimination was poorest for encounters aged 90–100 (ROC-AUC 0.58), and recall was low for encounters with missing race (14.7%).
- **Small subgroup samples:** several age and race groups contained few positive events, so their estimates are unstable.
- **Validation set reuse:** the validation set was used for model selection, calibration, and choosing risk cutoffs, which makes validation results slightly optimistic. The test set, used once, provides the unbiased estimate.
- **Calibration drift:** predicted risk slightly overestimated observed rates in the High and Medium tiers on test. A deployed model would need periodic recalibration as patient populations and readmission rates change.
- **Fixed thresholds and case mix:** the fixed 16.6% threshold flagged far fewer first-encounter patients (recall 21.5%). Capacity-based ranking is more robust than a fixed probability threshold.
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
│   ├── data.py                  # download data, build eligible cohort
│   ├── split_data.py            # patient-level train/validation/test split
│   ├── preprocessing.py         # feature engineering + preprocessing pipeline
│   ├── evaluation.py            # shared metric, capacity, and calibration functions
│   ├── tune.py                  # hyperparameter search (training set, grouped CV)
│   ├── train.py                 # train and compare models on validation
│   ├── calibrate.py             # calibrate XGBoost on validation
│   ├── risk_tiers.py            # choose risk-tier cutoffs on validation
│   ├── evaluate.py              # final held-out test evaluation
│   ├── compare_models.py        # paired test comparison vs. logistic regression
│   ├── subgroup_analysis.py     # performance by age, race, gender
│   ├── bootstrap.py             # patient-level bootstrap confidence intervals
│   └── sensitivity_analysis.py  # first-recorded-encounter analysis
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

### 7. Optionally re-run hyperparameter tuning

```bash
python src/tune.py
```

The selected hyperparameters are already set in `src/train.py`, so this step is only needed to reproduce the search.

### 8. Train and compare models

```bash
python src/train.py
```

This trains the majority-class baseline, logistic regression, random forest, and XGBoost; evaluates them on the validation set; and saves the fitted pipelines locally.

### 9. Calibrate the final model and choose risk-tier cutoffs

```bash
python src/calibrate.py
python src/risk_tiers.py
```

These steps use the validation set and save the calibrated model and the risk cutoffs used by all test-set scripts.

### 10. Run the final held-out test evaluation

```bash
python src/evaluate.py
```

### 11. Compare XGBoost with logistic regression on the test set

```bash
python src/compare_models.py
```

### 12. Run demographic subgroup analysis

```bash
python src/subgroup_analysis.py
```

### 13. Estimate patient-level bootstrap confidence intervals

```bash
python src/bootstrap.py
```

The final configuration uses **1,000 patient-level bootstrap samples**.

### 14. Run the first-recorded-encounter sensitivity analysis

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
