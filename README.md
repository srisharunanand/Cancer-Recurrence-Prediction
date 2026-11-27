# Cancer Recurrence Prediction (Breast Cancer, METABRIC)

Research prototype that ranks breast cancer patients by risk of recurrence after treatment.
**Live demo:** https://cancer-recurrence-prediction-gkggzpjsob5hmfbyvalu3h.streamlit.app/

> Not a clinical tool. Do not use for medical decisions.

## What it does
Enter 15 clinical features and get a risk score, a risk tier (Lower / Moderate / High)
and a SHAP waterfall chart showing which features pushed the score up or down.
Example patients, risk tiers, a SHAP explanation and a Cox-based recurrence-free curve.
<img width="1917" height="915" alt="image" src="https://github.com/user-attachments/assets/9eefd3dd-f7cc-4423-88ee-79405c4fe648" />
<img width="1917" height="910" alt="image" src="https://github.com/user-attachments/assets/b7c08141-5019-4351-a1dd-1eaabb4b4b61" />
<img width="1917" height="911" alt="image" src="https://github.com/user-attachments/assets/e10d1ed2-ce18-415c-bbe9-4921ef74b8c1" />

| Example | Risk tier | Recurrence-free at 5 yrs | Recurrence-free at 10 yrs |
| :--- | :--- | :---: | :---: |
| Low | Lower | 89% | 81% |
| Moderate | Moderate | 81% | 70% |
| High | High | 40% | 21% |

<img width="1917" height="907" alt="image" src="https://github.com/user-attachments/assets/2989b23c-9774-4f69-8caa-799291cc9278" />



## Dataset
METABRIC clinical data, 2,509 patients (2,488 after removing rows with no outcome).

## Pipeline
1. Cleaning: dropped high-missing columns, median/mode imputation, encoding, scaling
2. Removed data leakage (relapse-free months)
3. Compared 4 models: Logistic Regression, Random Forest, XGBoost, Gradient Boosting
4. Tuned with GridSearchCV; Logistic Regression performed best
5. SHAP for explainability
6. Cox Proportional Hazards for time-to-recurrence (in the notebook)

## Results (498 held-out patients)
| Model | ROC-AUC |
|---|---|
| Logistic Regression | 0.659 |
| Random Forest | 0.628 |
| XGBoost | 0.598 |
| Gradient Boosting | 0.596 |

Cox model C-index: 0.66

| Risk tier | Patients | Recurrence rate |
|---|---|---|
| Lower | 160 | 29.4% |
| Moderate | 191 | 35.6% |
| High | 147 | 58.5% |

Overall recurrence rate: 40.4%.

## Limitations
- ROC-AUC of 0.66 means modest discrimination
- High tier separates well; Lower and Moderate are hard to tell apart
- Scores are rankings, not calibrated probabilities
- Tier cutoffs were set from the same test set's score distribution
- Trained on one cohort (UK/Canada); not validated on other populations
- Clinical features only, no genomic data

## Tech
Python, scikit-learn, XGBoost, SHAP, lifelines, Streamlit

## Notebook
https://www.kaggle.com/code/srisharunanand/cancer-recurrence-model
