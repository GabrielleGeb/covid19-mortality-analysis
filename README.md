# COVID-19 Mortality Analysis Dashboard

> **Final Exam Project — Data Presentation and Visualization**

| Student ID | Name |
|---|---|
| C14230162 | Kenenza |
| C14230283 | Joshua |
| C14240170 | Gabrielle |

---

## Project Description

An interactive **Streamlit** dashboard for analyzing risk factors associated with COVID-19 patient mortality. This project covers exploratory data analysis (EDA), feature engineering, and machine learning modeling to predict patient mortality based on demographic conditions and comorbidities.

The dataset is sourced from Mexican COVID-19 patient medical records published on Kaggle.

---

## Project Structure

```
.
├── data/
│   └── Covid Data.csv          # Main dataset
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Loads dataset from the data/ directory
│   ├── preprocessing.py        # Data cleaning & target variable creation
│   ├── feature_engineering.py  # New feature creation (age groups, comorbidities)
│   ├── eda_visualization.py    # EDA visualization functions
│   └── evaluation.py           # SMOTE training & model evaluation
├── report.py                   # Streamlit application entry point
├── requirements.txt
└── README.md
```

---

## Dataset

- **Source:** [Kaggle — COVID-19 Dataset by meirnizri](https://www.kaggle.com/datasets/meirnizri/covid19-dataset)
- **File:** `data/Covid Data.csv`
- **Target variable:** `DIED` — derived from the `DATE_DIED` column
  - `0` → Patient survived (`DATE_DIED = '9999-99-99'`)
  - `1` → Patient deceased (valid date)

### Features Used

| Column | Description |
|---|---|
| `AGE` | Patient age |
| `SEX` | Gender |
| `PATIENT_TYPE` | Hospitalized / outpatient |
| `PNEUMONIA` | Pneumonia |
| `INTUBED` | Intubated |
| `DIABETES` | Diabetes |
| `COPD` | Chronic obstructive pulmonary disease |
| `ASTHMA` | Asthma |
| `INMSUPR` | Immunosuppression |
| `HIPERTENSION` | Hypertension |
| `CARDIOVASCULAR` | Cardiovascular disease |
| `OBESITY` | Obesity |
| `RENAL_CHRONIC` | Chronic kidney disease |
| `TOBACCO` | Tobacco use |
| `ICU` | ICU admission |

---

## Installation

### 1. Clone / Extract the Project

```bash
# Extract the zip file, then navigate to the project directory
cd "C14230162_C14230283_C14240170 (UAS PVD)"
```

### 2. Create a Virtual Environment (optional)

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Key dependencies required:

```
streamlit
pandas
numpy
scikit-learn
imbalanced-learn
matplotlib
seaborn
```

### 4. Run the Application

```bash
streamlit run report.py
```

The application will open in your browser at `http://localhost:8501`.

---

## How to Use

The dashboard has 4 sections accessible via the **sidebar**:

| Section | Content |
|---|---|
| **Introduction** | Project description, team members, and dataset source |
| **Basic Visualization** | EDA: target distribution, comorbidity analysis, age groups, correlation heatmap, ICU & intubation |
| **Machine Learning Modeling** | Model comparison, SMOTE training, confusion matrix, ROC curve, feature importance |
| **Final Conclusion** | Summary of findings and recommendations |

---

## 🔬 Machine Learning Pipeline

```
Raw Data
   │
   ▼
Preprocessing
 ├── Remove duplicates
 ├── Create target variable (DIED)
 ├── Clean invalid values (97/98/99 → NaN)
 └── Filter confirmed cases (CLASIFFICATION_FINAL ∈ {1,2,3})
   │
   ▼
Feature Engineering
 ├── AGE_GROUP        : 0-17, 18-39, 40-59, 60+
 ├── COMORBIDITY_COUNT: number of active comorbidities
 ├── ANY_COMORBIDITY  : presence/absence of comorbidity
 └── COMORBIDITY_GROUP: 0, 1, 2, 3+
   │
   ▼
Modeling
 ├── Train/Test Split (80:20, stratified)
 ├── SMOTE (minority class oversampling)
 └── Models:
      ├── Logistic Regression
      ├── Random Forest
      └── Gradient Boosting ← primary model
   │
   ▼
Evaluation
 ├── Confusion Matrix
 ├── ROC Curve & AUC
 ├── Classification Report
 └── Feature Importance
```

---

## 📁 Module Overview

### `src/data_loader.py`
Automatically loads `Covid Data.csv` from the `data/` directory relative to the file's location.

### `src/preprocessing.py`
- `preprocess_for_eda(path)` — full preprocessing pipeline for EDA
- `check_data_quality(df)` — check missing values & duplicates
- `remove_duplicates(df)` — remove duplicate rows
- `create_target(df)` — create the `DIED` column
- `clean_medical_values(df)` — replace 97/98/99 values with NaN
- `filter_confirmed_cases(df)` — filter confirmed cases only

### `src/feature_engineering.py`
- `create_age_group(df)` — bin age into 4 groups
- `create_comorbidity_features(df)` — count & flag comorbidities
- `create_comorbidity_group(df)` — group comorbidity counts
- `prepare_model_data(df)` — prepare features for modeling

### `src/evaluation.py`
- `train_with_smote(X_train, y_train, model_type)` — train with SMOTE balancing
- `evaluate_model(model, X_test, y_test)` — display confusion matrix, ROC curve, and feature importance in Streamlit

---

## Notes

- Make sure `data/Covid Data.csv` is present before running the application.
- The dataset is fairly large (~58 MB); the initial loading may take a few moments.
- SMOTE is executed when the **Machine Learning Modeling** section is selected, not at startup.