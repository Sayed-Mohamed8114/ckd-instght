# Codebase Guide

## Architecture

```mermaid
flowchart LR
  R[UCI ZIP / ARFF / Iris files] --> L[src/data_loader.py]
  L --> C[src/data_cleaning.py]
  C --> P[data/processed/cleaned_ckd.csv]
  P --> Q[src/preprocessing.py]
  Q --> T[src/model_training.py]
  T --> E[src/evaluation.py]
  E --> M[models/best_ckd_model.joblib]
  E --> F[reports and figures]
  M --> A[app.py]
  P --> A
```

## Notebooks

- `notebooks/01_data_understanding.ipynb`: loads the original full ARFF, inspects structure and data types, reports missing values and duplicates, and identifies the target distribution.
- `notebooks/02_data_cleaning_and_eda.ipynb`: cleans missing markers and text, converts numeric fields, creates EDA figures, explains cleaning decisions, and writes `data/processed/cleaned_ckd.csv`.
- `notebooks/03_data_preprocessing.ipynb`: separates features and target, identifies feature types, creates a stratified split, and validates the `ColumnTransformer` using median imputation, most-frequent imputation, scaling, and one-hot encoding.
- `notebooks/04_machine_learning_and_evaluation.ipynb`: compares six models and demonstrates loading the saved pipeline. The corrected training script in `train.py` is authoritative for nested-CV metrics and final model generation.

## Python modules

- `src/data_loader.py`: loads CKD ARFF data and general CSV/Excel files. `load_ckd_arff` parses the source robustly, `load_csv` and `load_excel` validate and read uploads, and `load_supported_dataset` dispatches by extension.
- `src/data_cleaning.py`: cleans missing markers, trims text, converts selected columns, identifies types, reports missing values, removes duplicates, and provides reusable missing-value handling.
- `src/eda.py`: returns dataset summaries, descriptive statistics, frequency tables, and group aggregations.
- `src/preprocessing.py`: defines numerical/categorical feature identification and creates the shared scikit-learn `ColumnTransformer`.
- `src/model_training.py`: constructs logistic regression, decision tree, random forest, KNN, SVM, and gradient boosting pipelines with the preprocessor.
- `src/evaluation.py`: calculates fold metrics, inner-CV model selection by CKD recall/macro F1/accuracy, nested outer-fold procedure evaluation, and separate fixed-algorithm outer-CV comparisons.
- `src/prediction.py`: loads `joblib` artifacts, validates CKD schemas, and produces individual or batch predictions and supported probabilities.
- `src/visualization.py`: creates reusable Plotly histogram, bar, box, scatter, and correlation visualizations.

## Application and scripts

- `app.py`: Streamlit entry point. It separates general-purpose uploaded-dataset analysis from fixed CKD model prediction and provides dashboard, explorer, cleaning, EDA, visualization, preprocessing, ML, prediction, and export pages.
- `train.py`: runs nested outer/inner CV, selects the final algorithm on inner-CV metrics, fits it on all cleaned records, and saves the pipeline, metadata, comparison CSV, historical holdout results, and evaluation figures.

## Tests

- `tests/test_data_cleaning.py`: missing markers, text trimming, missing reports, data types, and target normalization.
- `tests/test_preprocessing.py`: feature identification and pipeline construction.
- `tests/test_prediction.py`: model loading, valid prediction, and incompatible schema rejection.
- `tests/test_app_data_handling.py`: Iris CSV loading, synthetic Excel loading, and unsupported file rejection.
