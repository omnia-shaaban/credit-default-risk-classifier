# Credit Default Risk Classifier

End-to-end ML pipeline using PCA for dimensionality reduction, SVM with RBF kernel, 
and GridSearchCV hyperparameter tuning on a real-world classification problem.

## Results
- **Accuracy:** 77.6%
- **ROC-AUC:** 0.76
- **Dataset:** 30,000 records, 24 features (UCI Taiwan Credit Dataset)

## Pipeline
Raw data → Cleaning → Feature Engineering → StandardScaler → PCA (~15 components, 95% variance) → SVM (RBF kernel)

## Tech Stack
Python · Scikit-learn · Pandas · Seaborn · Streamlit · Joblib

## Key Decisions
- Train/test split **before** any preprocessing to prevent data leakage
- `class_weight='balanced'` + `f1_macro` scoring to handle 22% class imbalance  
- GridSearchCV across 45 combinations (C × gamma, 5-fold CV)
- PCA retained 95% variance while removing multicollinearity between bill/payment columns

## Project Structure
credit-default-risk-classifier/
│
├── notebook.ipynb        # full pipeline: EDA → cleaning → modeling → evaluation
├── app.py                # Streamlit web app for real-time inference
├── model.pkl             # serialized pipeline (scaler → PCA → SVM)
├── requirements.txt      # dependencies
└── README.md

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Dataset
[UCI Machine Learning Repository — Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
