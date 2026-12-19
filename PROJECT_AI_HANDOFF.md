# PROJECT AI HANDOFF

## 1. Project overview

CKD Insight is a local Streamlit and machine-learning project. It loads a chronic kidney disease ARFF dataset, cleans and explores it, compares six classifiers, evaluates them with cross-validation, saves a complete scikit-learn pipeline, and provides dataset analysis and CKD educational prediction.

Do not describe it as a clinically validated diagnostic system.

## 2. Exact repository structure

```text
.
├── .gitignore
├── README.md
├── app.py
├── train.py
├── requirements.txt
├── data/
│   ├── external_test/iris.csv
│   ├── processed/cleaned_ckd.csv
│   └── raw/
│       ├── chronic_kidney_disease.zip
│       ├── chronic_kidney_disease/
│       │   ├── Chronic_Kidney_Disease.rar
│       │   └── Chronic_Kidney_Disease/
│       │       ├── chronic_kidney_disease.arff
│       │       ├── chronic_kidney_disease_full.arff
│       │       └── chronic_kidney_disease.info.txt
│       ├── iris.zip
│       └── iris/
│           ├── Index
│           ├── bezdekIris.data
│           ├── iris.data
│           └── iris.names
├── docs/
│   ├── CODEBASE_GUIDE.md
│   ├── DATASET_GUIDE.md
│   ├── METHODOLOGY.md
│   ├── MODEL_AUDIT_REPORT.md
│   └── RESULTS_AND_FINDINGS.md
├── models/
│   ├── best_ckd_model.joblib
│   └── model_metadata.json
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning_and_eda.ipynb
│   ├── 03_data_preprocessing.ipynb
│   └── 04_machine_learning_and_evaluation.ipynb
├── reports/
│   ├── analysis_report.md
│   ├── historical_holdout_predictions.json
│   ├── historical_holdout_results.csv
│   ├── model_comparison.csv
│   ├── nested_cv_fold_metrics.json
│   ├── nested_cv_fold_selections.csv
│   ├── nested_cv_selection_frequency.json
│   ├── nested_cv_selection_results.csv
│   └── figures/
│       ├── confusion_matrix.png
│       ├── model_recall_comparison.png
│       ├── nested_cv_metrics.png
│       └── roc_curve.png
├── src/
│   ├── __init__.py
│   ├── data_cleaning.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── evaluation.py
│   ├── model_training.py
│   ├── prediction.py
│   ├── preprocessing.py
│   └── visualization.py
└── tests/
    ├── test_app_data_handling.py
    ├── test_data_cleaning.py
    ├── test_evaluation_correction.py
    ├── test_prediction.py
    └── test_preprocessing.py
```

## 3. Dataset details

The training source is `data/raw/chronic_kidney_disease/Chronic_Kidney_Disease/chronic_kidney_disease_full.arff`.

Verified actual full-ARFF shape:

- 397 rows
- 25 columns
- 24 feature columns
- one target column

Target:

- `CKD`: 248
- `Not CKD`: 149

Feature order:

1. `age`
2. `bp`
3. `sg`
4. `al`
5. `su`
6. `rbc`
7. `pc`
8. `pcc`
9. `ba`
10. `bgr`
11. `bu`
12. `sc`
13. `sod`
14. `pot`
15. `hemo`
16. `pcv`
17. `wc`
18. `rc`
19. `htn`
20. `dm`
21. `cad`
22. `appet`
23. `pe`
24. `ane`

Numerical: `age`, `bp`, `sg`, `al`, `su`, `bgr`, `bu`, `sc`, `sod`, `pot`, `hemo`, `pcv`, `wc`, `rc`.

Categorical: `rbc`, `pc`, `pcc`, `ba`, `htn`, `dm`, `cad`, `appet`, `pe`, `ane`.

No exact duplicate rows remain. The source `.info.txt` says 400 rows and 250/150 classes, but the actual full ARFF used by code has 397 rows and 248/149 classes.

## 4. Cleaning history

`load_ckd_arff`:

- parses `@attribute` and `@data`
- replaces `"?"` with `pd.NA`
- strips text
- renames `wbcc` to `wc` and `rbcc` to `rc`

Bug: after `pd.NA` is created, the parser converts it with `str(value)`, turning missing entries into `"<NA>"` strings. This affects categorical columns.

`clean_ckd_dataset`:

- replaces missing markers
- trims text
- coerces the 14 numerical columns
- drops duplicates
- normalizes target labels

Training uses no separate global imputation. It uses median and most-frequent imputation inside each pipeline.

## 5. Notebook execution order

1. `01_data_understanding.ipynb`: load and understand source structure.
2. `02_data_cleaning_and_eda.ipynb`: clean, visualize, and save `cleaned_ckd.csv`.
3. `03_data_preprocessing.ipynb`: feature split and fit demonstration.
4. `04_machine_learning_and_evaluation.ipynb`: historical holdout model comparison and saved pipeline demonstration.

The notebooks contain saved execution counts and outputs. The complete training authority is `train.py`, not notebook 04.

## 6. Source-file responsibilities

- `src/data_loader.py`: ARFF/CSV/Excel loading.
- `src/data_cleaning.py`: cleaning and missing-value utilities.
- `src/eda.py`: summaries and group/frequency calculations.
- `src/preprocessing.py`: numeric/categorical transformer construction.
- `src/model_training.py`: six pipeline definitions.
- `src/evaluation.py`: cross-validation and metrics.
- `src/prediction.py`: loading and individual/batch prediction.
- `src/visualization.py`: reusable Plotly figures.
- `train.py`: complete artifact-generation workflow.
- `app.py`: Streamlit UI and general-purpose analysis.
- `tests/*.py`: tests and data/pipeline checks.

## 7. Training workflow

```mermaid
flowchart TD
  A[python train.py] --> B[load full ARFF]
  B --> C[clean_ckd_dataset]
  C --> D[cleaned_ckd.csv]
  D --> E[X and y]
  E --> F[nested outer CV]
  F --> G[inner CV model selection]
  G --> H[evaluate outer test]
  E --> I[fixed-algorithm outer CV]
  E --> J[full-dataset inner CV]
  J --> K[final Logistic Regression]
  K --> L[fit on 397 rows]
  L --> M[joblib pipeline]
```

## 8. Preprocessing details

Numerical pipeline:

```text
SimpleImputer(strategy="median")
StandardScaler()
```

Categorical pipeline:

```text
SimpleImputer(strategy="most_frequent")
OneHotEncoder(handle_unknown="ignore")
```

Both are inside `ColumnTransformer` and inside each complete classifier pipeline.

Preprocessing is fit within training folds. It is not fit globally before CV.

## 9. Model comparison

Implemented models:

- Logistic Regression
- Decision Tree
- Random Forest
- KNN
- SVM
- Gradient Boosting

No hyperparameter grid exists.

Key saved fixed-outer-CV results:

- Logistic Regression: 1.000 all means
- SVM: 1.000 all means
- Random Forest: accuracy 0.998, recall 1.000
- Gradient Boosting: accuracy 0.990, recall 0.996
- KNN: accuracy 0.975, recall 0.960
- Decision Tree: about 0.970 accuracy, recall 0.975

The nested model procedure outer estimate is 1.000 for all reported metrics.

## 10. Evaluation methodology

- Stratified 5-fold inner CV
- Stratified 5-fold outer CV
- Shuffle: true
- Random seed: 42
- Selection priority: CKD recall, macro F1, accuracy
- Fixed outer-CV comparison: separate from nested procedure
- Historical holdout: 317 training / 80 test rows

Metrics:

- accuracy
- CKD precision
- CKD recall
- CKD F1
- macro F1
- ROC-AUC

Fold selections:

1. SVM
2. Logistic Regression
3. Logistic Regression
4. SVM
5. Logistic Regression

Full-dataset inner CV selected Logistic Regression.

## 11. Final model details

Artifact: `models/best_ckd_model.joblib`.

Type:

- top: `sklearn.pipeline.Pipeline`
- preprocessor: `ColumnTransformer`
- classifier: `LogisticRegression`

Estimator details:

- `C=1.0`
- `penalty=deprecated`/scikit representation; effectively not an explicit project grid
- `solver="lbfgs"`
- `tol=0.0001`
- `max_iter=1000`
- `random_state=42`
- `fit_intercept=True`
- `class_weight=None`

Verified classes:

- `CKD`
- `Not CKD`

The pipeline has 24 `feature_names_in_` and a 44-feature transformed classifier input.

Probabilities are supported.

Loading the model produced scikit-learn cross-version warnings because it was saved by 1.9.1 and loaded under 1.10.0.

## 12. Streamlit architecture

`app.py` navigation:

1. Dashboard
2. Data Explorer
3. Data Quality
4. Data Cleaning
5. EDA
6. Visualization
7. Export & Reports
8. CKD Model Evaluation
9. CKD Prediction

Prediction supports:

- selected cleaned-dataset record
- manual numerical/categorical entry

Prediction does not expose batch CSV prediction even though `src/prediction.py` defines `predict_batch`.

The app obtains the expected feature names primarily from `model_metadata.json`, then verifies every feature exists in the cleaned dataset.

## 13. Execution commands

Setup:

```bash
cd ckd_prediction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Training:

```bash
python train.py
```

Tests:

```bash
pytest -q
```

App:

```bash
streamlit run app.py
```

Notebook execution:

```bash
jupyter nbconvert --to notebook --execute notebooks/01_data_understanding.ipynb --output 01_data_understanding.ipynb --ExecutePreprocessor.timeout=600
jupyter nbconvert --to notebook --execute notebooks/02_data_cleaning_and_eda.ipynb --output 02_data_cleaning_and_eda.ipynb --ExecutePreprocessor.timeout=600
jupyter nbconvert --to notebook --execute notebooks/03_data_preprocessing.ipynb --output 03_data_preprocessing.ipynb --ExecutePreprocessor.timeout=600
jupyter nbconvert --to notebook --execute notebooks/04_machine_learning_and_evaluation.ipynb --output 04_machine_learning_and_evaluation.ipynb --ExecutePreprocessor.timeout=600
```

## 14. Known issues

### Critical

- `load_ckd_arff` converts real categorical missing values to `"<NA>"` strings.
- No independent external test set remains after full-dataset model selection.

### High

- Perfect metrics are highly optimistic for a 397-row historical dataset.
- Metadata/test mismatch: test expects `training_rows`, but metadata contains `dataset_rows` and `final_training_rows`.
- Saved artifact and environment have a scikit-learn version mismatch.
- Several existing docs contain stale or contradictory dataset counts and claims.

### Medium

- Original holdout code remains, and can be mistaken for final evaluation.
- No hyperparameter tuning.
- Manual values are parse-validated but not physiologically range-validated.
- Batch prediction exists only as a Python helper.
- App and module cleaning implementations duplicate logic.

### Low/informational

- `scipy.io.arff` is unused.
- Report names are hardcoded.
- Iris is unrelated to CKD training.
- No credentials or secret values were found in source files.

## 15. Facts that must not be guessed

- Do not claim the source has 400 rows: the full ARFF used in training has 397 rows.
- Do not claim 250 CKD / 150 Not CKD: actual parsed target counts are 248 / 149.
- Do not claim there are 3 cleaned duplicate rows: there are zero duplicate rows in the parsed source and cleaned CSV.
- Do not claim the nested metrics prove clinical validity.
- Do not call the historical holdout an unbiased final estimate.
- Do not say `train.py` performs hyperparameter tuning.
- Do not say the app has batch-upload prediction.
- Do not say preprocessing was fit globally; it is pipeline-contained and fit within folds.
- Do not claim every model was retrained now: only artifact loading and tests were executed; `train.py` was not rerun.
- Do not use old documentation as more authoritative than the ARFF and saved artifacts.

## 16. Files requiring no further inspection

All project source Python, all five test files, all four notebooks, all saved report CSV/JSON files, metadata, the model artifact, the dataset guide, and core source documentation were inspected.

Potential deeper investigation only:

- exact binary/model coefficients and per-fold inner grids are available in generated nested JSON but not needed for this handoff.
- external network/download provenance cannot be independently verified beyond README and source metadata.
- no deployment or clinical validation artifacts exist.
