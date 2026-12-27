# IT Customer Churn Analysis

Data cleansing, class-imbalance handling, and classification pipeline on **7,043 telecom/IT customer records** to predict customer churn.

## Data Cleansing & Preprocessing
- Converted malformed string-typed `TotalCharges` values (hidden empty strings) to numeric format.
- Removed null records and **22 duplicate rows** (`7,043` raw rows → `7,010` clean rows).
- Standardized text casing/whitespace across categorical columns and verified numeric distributions via IQR outlier analysis.
- Applied label encoding (binary features) and one-hot encoding (multi-class features), expanding to **41 modeling features**, scaled with `StandardScaler`.
- Balanced the **73.5% / 26.5%** class imbalance on the training split using **SMOTE**.

## Model Performance (Random Forest Classifier)

| Metric | Score |
| :--- | ---: |
| **Accuracy** | **79.46%** |
| **Precision** | **0.5484** |
| **F1-Score** | **0.5650** |

## Tech Stack
Python, pandas, NumPy, scikit-learn, imbalanced-learn (`SMOTE`), Matplotlib, Seaborn.

## Repository Structure
- `Final Project.ipynb` — Complete data cleaning, EDA, SMOTE balancing, and Random Forest evaluation notebook.
- `IT_customer_churn.csv` — Source dataset (7,043 rows, 20 columns).
- `docs/Technical report.docx` — Full technical cleansing & modeling report.
