# 💳 Credit Default Risk Classifier

> An end-to-end machine learning pipeline that predicts whether a credit card client will default on their next payment — from raw data ingestion to a deployed interactive web application.

---

## 🎯 Problem Statement

Credit default prediction is a critical challenge in the financial industry. This project builds a robust binary classification system on **30,000 real client records** from a Taiwan-based bank, identifying high-risk borrowers before default occurs — minimizing financial loss while maintaining fairness across client segments.

---

## 📊 Results

| Metric | Score |
|--------|-------|
| Accuracy | 77.6% |
| ROC-AUC | 0.76 |
| Class 1 Recall (defaulters caught) | 57% |
| Macro F1 | 0.69 |
| Test set size | 9,000 records |

> **Note:** Accuracy alone is misleading on imbalanced data (~78% non-default, ~22% default). ROC-AUC and F1 are the primary evaluation metrics here.

---

## 🔧 Pipeline Architecture

```
Raw Data (30,000 records)
        │
        ▼
┌─────────────────────┐
│   Train/Test Split  │  70/30 stratified — done FIRST to prevent leakage
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│   Data Cleaning     │  Fix invalid categories · Impute missing values · IQR capping
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│ Feature Engineering │  Utilization ratio · Total delay score · Payment-to-bill ratio
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  Encoding & Scaling │  OHE for MARRIAGE · StandardScaler on numerical cols only
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│        PCA          │  28 → ~15 components · 95% variance retained
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│    SVM (RBF)        │  GridSearchCV · 5-fold CV · 45 combinations · f1_macro
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│     Streamlit App   │  Real-time inference on new client data
└─────────────────────┘
```

---

## 🧠 Key Technical Decisions

- **Leakage prevention** — all preprocessing (imputation, scaling, PCA) fitted exclusively on training data and applied to test data via `.transform()` only
- **Class imbalance** — addressed using `class_weight='balanced'` inside SVC and `f1_macro` as the GridSearchCV scoring metric, ensuring both classes are treated with equal importance
- **Dimensionality reduction** — PCA removed multicollinearity between 6 highly correlated BILL_AMT columns, producing a cleaner input space for the SVM kernel
- **Hyperparameter tuning** — GridSearchCV explored 45 combinations (C × gamma) with 5-fold cross-validation, selecting parameters by generalization performance, not training fit

---

## 📁 Project Structure

```
credit-default-risk-classifier/
│
├── notebook.ipynb          # Full pipeline: EDA → cleaning → modeling → evaluation
├── app.py                  # Streamlit web app for real-time inference
├── model.pkl               # Serialized pipeline (StandardScaler → PCA → SVM)
├── requirements.txt        # Python dependencies
└── README.md
```

---

## 🚀 Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/omnia-shaaban/credit-default-risk-classifier.git
cd credit-default-risk-classifier

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the web app
streamlit run app.py
```

---

## 🗂️ Dataset

**Default of Credit Card Clients** — UCI Machine Learning Repository  
I-Cheng Yeh, Chung Hua University, Taiwan (2005)  
[→ View Dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

| Property | Value |
|----------|-------|
| Records | 30,000 |
| Features | 24 |
| Target | Binary (0 = no default, 1 = default) |
| Class ratio | 77.9% / 22.1% |

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-deployed-red)
![Pandas](https://img.shields.io/badge/Pandas-2.0-green)

| Category | Tools |
|----------|-------|
| ML & Modeling | Scikit-learn, SVM, PCA, GridSearchCV |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Deployment | Streamlit, Joblib |
