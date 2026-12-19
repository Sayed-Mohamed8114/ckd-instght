# CKD Insight - Complete Technical Reverse Engineering Guide

## 1. Executive summary

CKD Insight is a local educational Streamlit application for exploring CSV/Excel data and predicting chronic kidney disease. The repository contains reusable Python modules, four Jupyter notebooks, a saved scikit-learn pipeline, nested-CV reports, a general-purpose data-analysis UI, and a pytest suite.

The implemented CKD pipeline:

1. Loads `chronic_kidney_disease_full.arff`.
2. Cleans text and numeric fields and normalizes the target.
3. Separates 24 predictors from target `class`.
4. Uses 14 numerical features and 10 categorical features.
5. Builds one complete scikit-learn pipeline containing preprocessing and a classifier.
6. Uses stratified nested and fixed-model cross-validation.
7. Selects Logistic Regression from full-dataset inner CV.
8. Fits that pipeline on all 397 cleaned records.
9. Saves the pipeline and metadata for the Streamlit application.

This is a 397-row historical dataset, not a clinically validated diagnostic system.

## 2. Repository inventory

### Root files

| File | Size | Actual purpose |
|---|---:|---|
| `README.md` | 2,462 bytes | Setup, training, notebook, Streamlit, test, and prediction instructions |
| `app.py` | 37,299 bytes | Streamlit application entry point |
| `train.py` | 11,126 bytes | Training orchestration and artifact generation |
| `requirements.txt` | 214 bytes | Runtime, notebook, and test dependency constraints |
| `.gitignore` | 1,515 bytes | Excludes Python, virtual environment, notebook, test, secret, log, and build artifacts |

### `src/`

| File | Size | Actual purpose |
|---|---:|---|
| `src/__init__.py` | 56 bytes | Package marker |
| `src/data_loader.py` | 2,851 bytes | CKD ARFF parsing and CSV/Excel loading |
| `src/data_cleaning.py` | 3,752 bytes | Missing-marker replacement, trimming, conversion, target normalization, duplicate removal, and reusable missing-value handling |
| `src/eda.py` | 1,687 bytes | Dataset summary, statistics, frequency, and group aggregation helpers |
| `src/preprocessing.py` | 1,121 bytes | Numerical/categorical feature identification and `ColumnTransformer` construction |
| `src/model_training.py` | 1,409 bytes | Six scikit-learn pipeline definitions |
| `src/evaluation.py` | 9,535 bytes | Metrics, inner CV, nested CV, fixed outer-CV comparison |
| `src/prediction.py` | 1,735 bytes | Model loading, schema validation, individual and batch prediction |
| `src/visualization.py` | 1,408 bytes | Plotly chart helpers |

### `tests/`

| File | Size | Test area |
|---|---:|---|
| `tests/test_app_data_handling.py` | 852 bytes | Iris loading, synthetic Excel loading, unsupported extensions |
| `tests/test_data_cleaning.py` | 1,069 bytes | Marker replacement, trimming, types, target normalization |
| `tests/test_evaluation_correction.py` | 6,979 bytes | Pipeline structure, split separation, ranking, nested/fixed evaluation, reports, prediction |
| `tests/test_prediction.py` | 936 bytes | Model loading and incompatible schema |
| `tests/test_preprocessing.py` | 505 bytes | Feature types and preprocessor construction |

### `notebooks/`

| File | Size | Saved purpose |
|---|---:|---|
| `notebooks/01_data_understanding.ipynb` | 27,445 bytes | Load and inspect the CKD source |
| `notebooks/02_data_cleaning_and_eda.ipynb` | 285,231 bytes | Clean CKD data, perform EDA, save the processed CSV |
| `notebooks/03_data_preprocessing.ipynb` | 6,389 bytes | Feature separation, split, and preprocessor fit demonstration |
| `notebooks/04_machine_learning_and_evaluation.ipynb` | 109,258 bytes | Held-out model comparison and saved-pipeline demonstration |

The actual line in the inventory is 6,389 bytes for notebook 03, not the typographical “63,89” text above.

### `data/`

- `data/raw/chronic_kidney_disease.zip`: 19,410-byte project archive.
- `data/raw/chronic_kidney_disease/Chronic_Kidney_Disease.rar`: 19,260-byte RAR.
- `data/raw/chronic_kidney_disease/Chronic_Kidney_Disease/chronic_kidney_disease.arff`: 44,268 bytes.
- `data/raw/chronic_kidney_disease/Chronic_Kidney_Disease/chronic_kidney_disease_full.arff`: 47,277 bytes.
- `data/raw/chronic_kidney_disease/Chronic_Kidney_Disease/chronic_kidney_disease.info.txt`: 2,924-byte source metadata.
- `data/raw/iris.zip`: 3,738-byte Iris archive.
- `data/raw/iris/iris.data`, `bezdekIris.data`: 4,551 bytes each.
- `data/raw/iris/iris.names`: 2,998 bytes.
- `data/raw/iris/Index`: 105 bytes.
- `data/processed/cleaned_ckd.csv`: 48,784 bytes.
- `data/external_test/iris.csv`: 4,606 bytes.

### `models/`

- `models/best_ckd_model.joblib`: 7,210-byte complete scikit-learn `Pipeline`.
- `models/model_metadata.json`: 3,396-byte feature and evaluation metadata.

### `reports/`

- `reports/historical_holdout_results.csv`
- `reports/historical_holdout_predictions.json`
- `reports/model_comparison.csv`
- `reports/nested_cv_selection_results.csv`
- `reports/nested_cv_fold_selections.csv`
- `reports/nested_cv_fold_metrics.json`
- `reports/nested_cv_selection_frequency.json`
- `reports/analysis_report.md`
- `reports/figures/confusion_matrix.png`
- `reports/figures/model_recall_comparison.png`
- `reports/figures/nested_cv_metrics.png`
- `reports/figures/roc_curve.png`

### `docs/`

Five existing Markdown documents describe the codebase, dataset, methodology, audit, and findings. They are not authoritative where they conflict with the actual source or saved artifacts; several contain outdated claims and are identified in the audit section.

## 3. Dataset forensic analysis

### Source

The source metadata identifies L. Jerlin Rubini, Dr. P. Soundarapandian, and Dr. Eswaran and says the dataset is the Chronic Kidney Disease dataset from UCI. The project stores the UCI ZIP and extracted ARFF locally.

The source `.info.txt` says 400 instances and 250 CKD / 150 Not CKD. The actual project-used `chronic_kidney_disease_full.arff` contains 397 rows and the loader returns:

- 248 `ckd`
- 149 `notckd`
- 397 rows
- 25 columns

Therefore, the 400-row and 250/150 claims in documentation are source metadata, not the actual parsed full-ARFF shape used by training.

### Feature list

The 24 features are:

`age`, `bp`, `sg`, `al`, `su`, `rbc`, `pc`, `pcc`, `ba`, `bgr`, `bu`, `sc`, `sod`, `pot`, `hemo`, `pcv`, `wc`, `rc`, `htn`, `dm`, `cad`, `appet`, `pe`, `ane`.

The target is `class`.

The source-supported numerical features are:

`age`, `bp`, `bgr`, `bu`, `sc`, `sod`, `pot`, `hemo`, `pcv`, `wc`, `rc`, `sg`, `al`, `su`.

The source-supported categorical features are:

`rbc`, `pc`, `pcc`, `ba`, `htn`, `dm`, `cad`, `appet`, `pe`, `ane`.

The 397 raw ARFF values are initially parsed as objects because `load_ckd_arff` constructs a DataFrame from text. The cleaner converts the 14 numerical features with `pd.to_numeric(errors="coerce")`. It does not convert the categorical features to category dtype, so they remain object dtype.

### Missing values and the ARFF loader bug

The actual source contains textual `?` values. `load_ckd_arff` performs `df.replace("?", pd.NA)`, then iterates object columns and maps values with:

```python
lambda value: value.decode("utf-8").strip()
if isinstance(value, bytes)
else str(value).strip()
```

This converts `pd.NA` into the string `"<NA>"`, not a real null value. The immediately observed raw loader result has:

- no `NaN` values according to `isna()`
- `<NA>` strings in many columns

`clean_ckd_dataset` replaces `"?"`, `"na"`, `"n/a"`, `"null"`, `"none"`, `""`, and `"  "`, but not `"<NA>"`. It then numeric-coerces numeric columns, causing `<NA>` strings in numeric fields to become actual `NaN`. It does not perform a second missing conversion for categorical columns, so categorical `<NA>` strings remain ordinary strings.

Before and after cleaning:

| Item | Raw loader result | Cleaned CSV |
|---|---:|---:|
| Rows | 397 | 397 |
| Columns | 25 | 25 |
| Duplicates | 0 | 0 |
| CKD | 248 | 248 |
| Not CKD | 149 | 149 |
| Real numeric `NaN` values | None in loader; numerical conversion happens later | age 9, bp 12, sg 47, al 46, su 49, bgr 43, bu 19, sc 17, sod 85, pot 86, hemo 52, pcv 70, wc 105, rc 130 |
| Categorical real `NaN` values | 0 before cleaner bug is fixed | 0; `<NA>` remains text |

The final pipeline's `SimpleImputer(strategy="most_frequent")` still sees `<NA>` as a category and may impute it based on mode only if actual null values exist. Unknown categories are handled by one-hot encoding.

### Cleaned numerical ranges

Selected cleaned results:

| Feature | Min | Median | Max |
|---|---:|---:|---:|
| age | 2.0 | 54.5 | 90.0 |
| bp | 50.0 | 80.0 | 180.0 |
| sg | 1.005 | 1.020 | 1.025 |
| al | 0.0 | 0.0 | 5.0 |
| su | 0.0 | 0.0 | 5.0 |
| bgr | 22.0 | 121.0 | 490.0 |
| bu | 1.5 | 42.0 | 391.0 |
| sc | 0.4 | 1.3 | 76.0 |
| sod | 4.5 | 138.0 | 163.0 |
| pot | 2.5 | 4.4 | 47.0 |
| hemo | 3.1 | 12.6 | 17.8 |
| pcv | 9.0 | 40.0 | 54.0 |
| wc | 2,200 | 8,000 | 26,400 |
| rc | 2.1 | 4.8 | 8.0 |

### Target distribution

The cleaned set is 62.47% CKD and 37.53% Not CKD:

- CKD: 248
- Not CKD: 149

It is moderately imbalanced rather than balanced.

## 4. Chronological cleaning workflow

The authoritative source path is `train.py` `ARFF_PATH`.

1. `load_ckd_arff` parses `@attribute` names and `@data` rows.
2. It replaces source `"?"` with `pd.NA`.
3. It strips text, but turns `pd.NA` into `"<NA>"`.
4. It renames `wbcc` to `wc` and `rbcc` to `rc`.
5. `clean_ckd_dataset` copies the frame and replaces marker variants.
6. Text columns are trimmed.
7. 14 numerical names are converted with `pd.to_numeric(..., errors="coerce")`.
8. Exact duplicate rows are removed. No duplicates remain.
9. `ckd` becomes `CKD`; `notckd` becomes `Not CKD`.
10. `cleaned.to_csv(...)` writes `data/processed/cleaned_ckd.csv`.
11. `X = cleaned.drop(columns=["class"])`; `y = cleaned["class"]`.

`src/data_cleaning.handle_missing_values` exists for reusable cleaning but is not called by `train.py`. The training pipeline instead imputes median and most-frequent values.

## 5. Notebook-by-notebook analysis

### `notebooks/01_data_understanding.ipynb`

Purpose: establish source structure and quality. It has 15 saved cells.

- Cell 1 imports `Path`, `sys`, `pandas`, and `load_ckd_arff`.
- Cell 2 defines the full-ARFF project-relative path.
- Cell 3 loads the frame and displays `(397,25)`.
- Cell 5 calls `DataFrame.info()` and `head(10)`.
- Cell 7 displays the tail and column names.
- Cell 9 displays `describe(include="all").T`.
- Cell 11 calculates missing counts and percentages and duplicate count.
- Cell 13 calculates target frequency.

The notebook is an understanding/exploration artifact, not the final training orchestrator.

### `notebooks/02_data_cleaning_and_eda.ipynb`

Purpose: clean and visualize the CKD data. It has 19 saved cells.

- Imports `matplotlib`, `seaborn`, loader, cleaner, and missing report.
- Loads the full ARFF and calls `missing_value_report(raw)`.
- Calls `clean_ckd_dataset(raw)` and prints its shape.
- Displays cleaned descriptive statistics and missing-value counts.
- Creates a target count plot.
- Creates histograms for all numerical columns.
- Creates a numerical correlation heatmap.
- Creates box plots for `age`, `hemo`, `bu`, and `sc` by class.
- Writes `data/processed/cleaned_ckd.csv`.
- Separates numerical and categorical columns for display.

### `notebooks/03_data_preprocessing.ipynb`

Purpose: demonstrate feature separation and preprocessing. It has 10 saved cells.

- Reads the cleaned CSV.
- Drops `class` into `X` and assigns `class` to `y`.
- Calls `split_feature_types`.
- Performs an 80/20 stratified split with seed 42.
- Calls `create_preprocessor`.
- Calls `fit` only on `X_train`, then transforms `X_train`.
- The saved transformed training shape should reflect 14 numerical plus 44 one-hot/categorical columns; the final Logistic Regression reports 44 fitted classifier features.

### `notebooks/04_machine_learning_and_evaluation.ipynb`

Purpose: demonstrate the original holdout comparison and saved-pipeline loading. It has 12 saved cells.

- Loads cleaned data and recreates the 80/20 split.
- Calls `build_models(create_preprocessor(...))`.
- Calls `evaluate_model` for each model.
- Calls `build_comparison_table`, sorts test recall in source code, and plots test metrics.
- Displays a saved confusion-matrix figure.
- Loads the final joblib pipeline and predicts one test row.

Its holdout workflow is experimental/historical and is not the corrected nested-CV training workflow. The saved Markdown summary references no new training, while `train.py` is authoritative for nested-CV artifacts.

## 6. Source code audit

### `src/data_loader.py`

Imports: `Path`, `typing.Tuple`, `pandas`, `scipy.io.arff`.

- `load_ckd_arff(path)`: custom line parser for ARFF attributes and data. It raises `FileNotFoundError` if absent, replaces `"?"` with `pd.NA`, renames WBCC/RBCC, and contains the `<NA>` string conversion bug.
- `load_csv(path)`: validates `.csv` and returns `pd.read_csv`; wraps read exceptions as `ValueError`.
- `load_excel(path)`: validates `.xlsx`/`.xls` and reads with Pandas.
- `load_supported_dataset(path)`: dispatches CSV or Excel by suffix.
- `inspect_uploaded_file(filename)`: returns `"csv"`/`.csv` or `"excel"`/`.xlsx` and raises for unsupported names.

`scipy.io.arff` is imported but not used in `load_ckd_arff`.

### `src/data_cleaning.py`

Constants:

- `MISSING_MARKERS = ("?", "na", "n/a", "null", "none", "", "  ")`

Functions:

- `replace_missing_markers(df, markers=None)`: copies and replaces markers with `pd.NA`.
- `trim_text(df)`: trims object/string values.
- `convert_selected_columns(df, conversions)`: numeric, category, or datetime conversion.
- `clean_ckd_dataset(df)`: performs the CKD-specific cleaning sequence.
- `identify_column_types(df)`: numeric versus nonnumeric.
- `missing_value_report(df)`: counts and percentages.
- `handle_missing_values(...)`: median/mean/drop/constant numeric and most-frequent/drop/constant categorical strategies.

`clean_ckd_dataset` removes exact duplicates and normalizes `ckd/notckd`. It does not impute values.

### `src/preprocessing.py`

`split_feature_types(df,target)` drops the target and uses Pandas numeric dtype selection.

`create_preprocessor(numerical_columns,categorical_columns)` returns a `ColumnTransformer`:

- numerical pipeline: `SimpleImputer(strategy="median")` -> `StandardScaler`
- categorical pipeline: `SimpleImputer(strategy="most_frequent")` -> `OneHotEncoder(handle_unknown="ignore")`

The pipeline structure prevents preprocessing fitted on outer-test data, because the complete pipeline is cloned and fitted by scikit-learn in each CV fold.

### `src/model_training.py`

`RANDOM_SEED = 42`.

`build_models(preprocessor)` returns:

| Name | Class | Important parameters |
|---|---|---|
| Logistic Regression | `sklearn.linear_model.LogisticRegression` | `max_iter=1000`, `random_state=42` |
| Decision Tree | `sklearn.tree.DecisionTreeClassifier` | `random_state=42` |
| Random Forest | `sklearn.ensemble.RandomForestClassifier` | `n_estimators=150`, `random_state=42`, `n_jobs=-1` |
| KNN | `sklearn.neighbors.KNeighborsClassifier` | `n_neighbors=5` |
| SVM | `sklearn.svm.SVC` | `probability=True`, `random_state=42` |
| Gradient Boosting | `sklearn.ensemble.GradientBoostingClassifier` | `random_state=42` |

No hyperparameter grid or tuning is implemented.

### `src/evaluation.py`

Key constants and functions:

- `CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- `evaluate_model` performs training-only CV and then one held-out fit/prediction.
- `build_comparison_table` sorts by test recall descending.
- `calculate_metrics` calculates accuracy, CKD precision, CKD recall, CKD F1, macro F1, and ROC-AUC.
- `rank_inner_cv_results` ranks `(recall_mean, macro_f1_mean, accuracy_mean)` lexicographically.
- `select_model_with_inner_cv` runs 5-fold stratified inner CV for all six models.
- `nested_outer_evaluation` runs outer 5-fold selection and evaluation.
- `fixed_model_outer_evaluation` evaluates each fixed algorithm on identical outer folds.

The fixed outer comparison is different from the nested model-selection procedure. This distinction is implemented correctly in the corrected code.

### `src/prediction.py`

- `load_model(path)` validates existence and calls `joblib.load`.
- `validate_prediction_schema(input_df, required_columns)` requires exact set: no missing and no extra columns.
- `predict_individual(model,input_values)` creates one-row DataFrame and calls `predict` and optionally `predict_proba`.
- `predict_batch(model,input_df,required_columns)` validates the exact schema, predicts, and appends `predicted_class` plus class probability columns.

The app does not currently call `predict_batch`; it implements individual and selected-record prediction.

### `train.py`

This is the actual training entry point.

- Defines project-root-relative `ARFF_PATH` and seed 42.
- Creates directories.
- Loads and cleans the full ARFF.
- Writes `cleaned_ckd.csv`.
- Separates `X` and `y`.
- Calls nested outer evaluation.
- Calls fixed outer evaluation.
- Saves CSV and JSON report artifacts.
- Calls full-dataset inner-CV selection.
- Fits the selected pipeline on all 397 records.
- Joblib-dumps the pipeline.
- Produces a historical 80/20 holdout table.
- Writes plots and metadata.
- Predicts the first row only as a console demonstration.

The exact command is `python train.py`.

### `app.py`

The app uses a module-level `ROOT`, four absolute project paths, Streamlit session state, a sidebar uploader, and nine radio navigation pages.

Session state keys:

- `source_df`
- `working_df`
- `source_name`
- `source_hash`
- `cleaning_applied`
- `generated_chart_html`
- `generated_chart_name`
- `analysis_report`
- `cleaning_log`

Uploaded CSV/Excel files reset the active workspace. The file hash is MD5, used only to detect dataset changes. The default workspace is `cleaned_ckd.csv`.

Pages:

1. Dashboard: KPIs, column-type counts, pie chart, 10-row preview.
2. Data Explorer: first 100 rows, last 100 rows, schema.
3. Data Quality: missing report, missing chart, duplicate rows.
4. Data Cleaning: missing-marker string, trim, duplicate removal, and numeric/categorical fill choices.
5. EDA: numerical statistics, categorical frequencies, grouped aggregations, correlation.
6. Visualization: histogram, bar, pie, box, scatter, line, and heatmap; stores generated HTML.
7. Export & Reports: CSV/Excel export, Markdown analysis report, visualization download, cleaning log.
8. CKD Model Evaluation: lists and downloads saved reports, model, and metadata.
9. CKD Prediction: selected dataset row or manual entry.

The app exact-set schema is derived primarily from metadata `feature_columns`. It validates dataset features exist but does not enforce all exact 24 dtype/range constraints. Numerical manual values are text-typed, invalid strings are rejected, and missing values become `np.nan`. Categorical values are chosen from existing values or `Missing`.

## 7. Preprocessing and leakage

### Correct leakage protection

Numerical and categorical preprocessing is part of every model pipeline. It is fit inside scikit-learn CV rather than by a global preprocessor fit before splitting. There is no target column in `X`.

In nested CV:

- Outer training partition is used for inner CV.
- Inner training folds fit preprocessing only on inner-fold training rows.
- Inner validation folds are not used to fit preprocessing.
- Outer-test rows are not used for model selection or preprocessing fit.
- The selected pipeline is refitted on the complete outer-training partition.

### Missing-value caveat

Categorical missing markers from the ARFF loader remain `<NA>` strings. This is not direct target leakage but changes missingness semantics and causes the cleaner to fail to represent categorical missing values as null.

## 8. Machine-learning models

### Logistic Regression

Uses `LogisticRegression(max_iter=1000, random_state=42)`. It models a linear decision boundary after scaling and one-hot encoding. It has coefficients and supports probabilities. It is the final saved model.

### Decision Tree

Uses `DecisionTreeClassifier(random_state=42)`. It creates axis-aligned decision rules. It is flexible but prone to overfitting and unstable with small data.

### Random Forest

Uses 150 bagged trees with seed 42 and parallel jobs. It reduces variance and supports probability. It is slower but robust.

### KNN

Uses five neighbors. It is distance based after scaling and one-hot encoding. It can be sensitive to high-dimensional sparse encoded features and irrelevant categories.

### SVM

Uses `SVC(probability=True, random_state=42)`. Default kernel and regularization values come from scikit-learn. It can create nonlinear boundaries and supports probabilities when `probability=True`.

### Gradient Boosting

Uses `GradientBoostingClassifier(random_state=42)` with default library hyperparameters. It sequentially adds weak learners and can capture nonlinear patterns.

No hyperparameter tuning is implemented for any model.

## 9. Training workflow

```mermaid
flowchart TD
  A[python train.py] --> B[load_ckd_arff full ARFF]
  B --> C[clean_ckd_dataset]
  C --> D[cleaned_ckd.csv]
  D --> E[X = 24 features<br/>y = class]
  E --> F[split_feature_types]
  F --> G[create_preprocessor]
  G --> H[nested outer CV<br/>5 folds]
  H --> I[inner CV 5 folds per outer training partition]
  I --> J[rank by CKD recall, macro F1, accuracy]
  J --> K[evaluate selected model on outer test partition]
  K --> L[aggregate nested procedure estimate]
  E --> M[fixed outer-CV comparison]
  M --> N[model_comparison.csv]
  E --> O[full-dataset inner CV]
  O --> P[select Logistic Regression]
  P --> Q[fit complete pipeline on 397 rows]
  Q --> R[joblib saved pipeline]
  Q --> S[historical 80/20 holdout report]
  Q --> T[metadata and plots]
```

Nested outer-loop selection:

- Fold 1: SVM
- Fold 2: Logistic Regression
- Fold 3: Logistic Regression
- Fold 4: SVM
- Fold 5: Logistic Regression

Frequency:

- Logistic Regression: 3
- SVM: 2
- Decision Tree: 0
- Random Forest: 0
- KNN: 0
- Gradient Boosting: 0

Full-dataset inner CV selected Logistic Regression, and the final pipeline was fitted on all 397 rows.

## 10. Evaluation artifacts

### Nested model-selection procedure

`reports/nested_cv_selection_results.csv` reports 1.000 mean ± 0.000 for accuracy, CKD precision, CKD recall, CKD F1, macro F1, and ROC-AUC.

This estimate has perfect values but is based on a small, highly separable dataset and should not be interpreted as proof of clinical performance.

### Fixed-algorithm outer-CV comparison

Actual `reports/model_comparison.csv` values:

| Model | Accuracy | Precision | Recall | F1 | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| SVM | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Random Forest | 0.998 ± 0.006 | 0.996 ± 0.009 | 1.000 ± 0.000 | 0.998 ± 0.004 | 0.997 ± 0.006 | 1.000 ± 0.000 |
| KNN | 0.975 ± 0.018 | 1.000 ± 0.000 | 0.960 ± 0.028 | 0.979 ± 0.015 | 0.974 ± 0.018 | 0.998 ± 0.005 |
| Gradient Boosting | 0.990 ± 0.011 | 0.988 ± 0.018 | 0.996 ± 0.009 | 0.992 ± 0.008 | 0.989 ± 0.011 | 1.000 ± 0.000 |
| Decision Tree | 0.970 ± 0.014 | 0.976 ± 0.017 | 0.975 ± 0.009 | 0.976 ± 0.011 | 0.968 ± 0.015 | 0.968 ± 0.017 |

Values can differ in table precision from the CSV, whose exact source values are authoritative.

### Historical holdout

The 80/20 split has 317 train rows and 80 test rows, stratified by seed 42.

Actual CSV:

| Model | Accuracy | Precision | Recall | F1 | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Decision Tree | 0.9375 | 0.95918 | 0.940 | 0.94949 | 0.93376 | 0.93667 |
| Random Forest | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| KNN | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| SVM | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Gradient Boosting | 0.975 | 0.96154 | 1.000 | 0.98039 | 0.97295 | 1.000 |

The held-out artifact is historical and not a final independent estimate.

## 11. Final model and metadata

Loading the saved artifact under the local `.venv` produced scikit-learn 1.10 `InconsistentVersionWarning` because the artifact was serialized under scikit-learn 1.9.1.

Verified structure:

- top object: `sklearn.pipeline.Pipeline`
- step 1: `preprocessor`
- step 2: `classifier`
- classifier: `LogisticRegression`
- classes: `["CKD","Not CKD"]`
- `feature_names_in_`: all 24 feature names
- transformed classifier feature count: 44
- `C`: 1.0
- `solver`: `lbfgs`
- `tol`: 0.0001
- `max_iter`: 1000
- `random_state`: 42
- `fit_intercept`: True
- `class_weight`: None
- `n_iter_`: [16]

The preprocessor contains 14 numeric columns and 10 categorical columns.

The metadata fields include project name, algorithm, target, target classes, feature lists, training dataset, dataset dimensions, seed, missing-value strategy, evaluation settings, nested metrics, fold selections, fixed report path, full-dataset inner-CV metrics, historical split information, training date, and disclaimer.

Important inconsistency: metadata uses `dataset_rows`, `dataset_columns`, `dataset_features`, `final_training_rows`, and `training_dataset`, but test code expects `training_rows`, which does not exist. This caused one of 21 pytest tests to fail.

## 12. Streamlit prediction flow

```mermaid
flowchart TD
  A[CKD Prediction page] --> B[load metadata]
  B --> C[load joblib pipeline]
  C --> D[get 24 features]
  D --> E[load cleaned_ckd.csv]
  E --> F{prediction mode}
  F --> G[select existing row]
  G --> H[preserve 24 feature values]
  H --> I[model.predict]
  F --> J[manual form]
  J --> K[validate numerical strings]
  K --> L[construct one-row DataFrame]
  L --> I
  I --> M[format CKD or Not CKD]
  I --> N[predict_proba class table]
```

The app supports:

- prediction from a selected cleaned-dataset row
- manual prediction

It does not expose `predict_batch` through the UI, although the reusable function exists.

## 13. Testing

The command actually executed was:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider
```

Result:

- 20 passed
- 1 failed
- 36 warnings

The failure is `test_saved_metadata_matches_saved_model_and_schema`: it accesses missing key `metadata["training_rows"]`.

The warnings include scikit-learn cross-version deserialization warnings because the model was saved by 1.9.1 and loaded by 1.10.0.

## 14. Honest technical audit

### Critical

1. **Actual categorical missing values are corrupted**
   - Evidence: `load_ckd_arff` converts `pd.NA` to `"<NA>"`.
   - Impact: categorical missingness is represented as a valid category, and imputation may encode `" <NA>"` semantics incorrectly.
   - Correction: preserve `pd.NA`, handle it before text conversion, and fit pipeline imputation on real null values.

2. **No independent final generalization estimate after model selection**
   - Evidence: full-dataset inner CV selects Logistic Regression, and the pipeline is fitted on all 397 rows.
   - Impact: perfect nested-CV metrics are strong evidence but cannot be replaced by an independently withheld external test set.
   - Correction: obtain an external/temporal cohort or retain a lockbox test set separated before model selection.

### High

1. **Perfect reported metrics are optimistic**
   - Evidence: nested and fixed-CV tables report 1.000 in many entries.
   - Impact: highly separable data or missingness patterns can make model performance look better than external clinical reality.
   - Correction: external validation, calibration, confidence intervals, and class-specific per-fold reporting.

2. **Small historical cohort**
   - Evidence: 397 rows, 248 CKD / 149 Not CKD.
   - Impact: limited population diversity and selection bias.
   - Correction: larger, multi-site, prospective validation.

3. **Metadata/test mismatch**
   - Evidence: test expects `training_rows`, metadata provides `dataset_rows` and `final_training_rows`.
   - Impact: suite failure.
   - Correction: add `training_rows` or update the test consistently to an existing field.

4. **Scikit-learn version mismatch**
   - Evidence: artifact produced with 1.9.1, environment loads with 1.10.0.
   - Impact: deserialization warnings and possible incompatibilities.
   - Correction: pin one exact package version and retrain/replace the artifact.

### Medium

1. **Missing categorical handling**
   - Evidence: source category values become `<NA>` text.
   - Impact: category cardinality and imputation differ from intended missing handling.

2. **Old holdout code and artifacts remain in the repository**
   - Evidence: `evaluate_model`, notebook 04, and historical files.
   - Impact: users may confuse exploratory held-out results with nested-CV estimates.
   - Correction: clearly label historical artifacts and keep separate sections.

3. **Existing documentation conflicts**
   - Evidence: `docs/DATASET_GUIDE.md` claims 250 CKD / 147 Not CKD and 3 duplicate removals; actual full ARFF has 248 / 149 and zero duplicates.
   - Impact: misleading data facts.

4. **No hyperparameter tuning**
   - Evidence: all classifier constructions use defaults or fixed simple values.
   - Impact: models may be underconfigured and comparisons are incomplete.

5. **Manual app has weak range validation**
   - Evidence: numerical values only check parseability, not realistic physiological ranges.
   - Impact: impossible values can reach the model.

6. **Batch prediction is implemented but not exposed in Streamlit**
   - Evidence: `predict_batch` exists; app uses individual mode.
   - Impact: CSV batch prediction is not available through UI.

7. **MD5 for uploaded-file change detection**
   - Evidence: MD5 is used for session-state cache invalidation.
   - Impact: not security-sensitive, although a stronger hash would be unnecessary but conventional.

### Low

1. **Unused imports**
   - `scipy.io.arff` is imported in `data_loader.py` but unused.
   - `numpy`, `json`, and `datetime` usage in app is valid.

2. **Duplicated cleaning logic**
   - `src/data_cleaning.handle_missing_values` and app `clean_dataset` independently implement cleaning.

3. **Repeated imports and notebook code**
   - Notebooks duplicate feature/type and split logic.

4. **Hardcoded report names and paths**
   - Mostly project-relative constants, but app report list is hardcoded.

5. **History artifacts contain generated-only data**
   - `historical_holdout_predictions.json` is 2,437 displayed lines and should remain labeled exploratory.

### Informational

- The project has no credentials or secret setup in source.
- `.gitignore` excludes `.streamlit/secrets.toml`, `.env`, keys, and virtual environments.
- `data/external_test/iris.csv` is unrelated to CKD and is only for general-purpose app testing.
- The final pipeline includes preprocessing, so application-side scaling is not required.

## 15. Execution guide

Required repository dependencies are in `requirements.txt`. The README supports Python 3 virtual environments.

Ubuntu setup:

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

Streamlit:

```bash
streamlit run app.py
```

Open `http://localhost:8501` unless Streamlit prints another URL.

Notebook execution commands supported by README:

```bash
jupyter nbconvert --to notebook --execute notebooks/01_data_understanding.ipynb --output 01_data_understanding.ipynb --ExecutePreprocessor.timeout=600
jupyter nbconvert --to notebook --execute notebooks/02_data_cleaning_and_eda.ipynb --output 02_data_cleaning_and_eda.ipynb --ExecutePreprocessor.timeout=600
jupyter nbconvert --to notebook --execute notebooks/03_data_preprocessing.ipynb --output 03_data_preprocessing.ipynb --ExecutePreprocessor.timeout=600
jupyter nbconvert --to notebook --execute notebooks/04_machine_learning_and_evaluation.ipynb --output 04_machine_learning_and_evaluation.ipynb --ExecutePreprocessor.timeout=600
```

Common issues:

- Missing model: run `python train.py`.
- Missing source ARFF: restore `data/raw/chronic_kidney_disease/Chronic_Kidney_Disease/chronic_kidney_disease_full.arff`.
- Unsupported uploaded format: use CSV or `.xlsx`/`.xls`.
- App prediction schema mismatch: use metadata `feature_columns`.
- Scikit-learn incompatibility: use the dependencies in `requirements.txt` and retrain if warnings persist.

## 16. Architecture diagrams

### Repository architecture

```mermaid
flowchart LR
  RAW[data/raw] --> LOADER[src/data_loader.py]
  LOADER --> CLEAN[src/data_cleaning.py]
  CLEAN --> CSV[data/processed/cleaned_ckd.csv]
  CSV --> PRE[src/preprocessing.py]
  PRE --> MODELS[src/model_training.py]
  CSV --> TRAIN[train.py]
  MODELS --> TRAIN
  TRAIN --> EVAL[src/evaluation.py]
  EVAL --> JOBLIB[models/best_ckd_model.joblib]
  EVAL --> REPORTS[reports/]
  EVAL --> META[models/model_metadata.json]
  CSV --> APP[app.py]
  JOBLIB --> APP
  META --> APP
  NOTEBOOKS[notebooks/] --> CSV
```

### Prediction architecture

```mermaid
flowchart TD
  USER[Streamlit user] --> MODE{prediction mode}
  MODE --> ROW[selected CKD row]
  MODE --> MANUAL[manual form]
  ROW --> FRAME[pandas one-row frame]
  MANUAL --> VALID[parse and validate numbers]
  VALID --> FRAME
  FRAME --> PIPE[pipeline joblib]
  PIPE --> IMP[median/most-frequent imputation]
  IMP --> SCALE[scale numerical features]
  SCALE --> OHE[one-hot categorical features]
  OHE --> LR[Logistic Regression]
  LR --> CLASS[predict class]
  LR --> PROB[predict_proba]
```

## 17. File-dependent fact list

- There is no Dockerfile or `.devcontainer` configuration in the repository.
- There is no database or API server.
- There is no authentication or secrets integration.
- There is no license file.
- There is no application-specific `.streamlit/config.toml`.
- The Iris dataset is tested for general loading only.
- The app is the only Streamlit entry point.
- `train.py` is the only complete training orchestration script.
- `pytest` is the test runner.
- No deployment configuration is present.

## 18. Remaining unknowns

The repository does not provide a true external clinical cohort, source download timestamp, original exact source archive provenance beyond the stored files, or independent calibration data.

It does not record which scikit-learn 1.9.1 environment produced the saved model. The artifact loading environment is 1.10.0.

The existing `docs/MODEL_AUDIT_REPORT.md` contains a historical mismatch analysis and may conflict with corrected artifacts. It should be read as evidence, not as an unconditionally authoritative audit.
