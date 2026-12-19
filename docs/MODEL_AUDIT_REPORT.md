# Strict Scientific and Technical Model Audit

## Correction Status: Corrected

This audit's original **Invalid evaluation** verdict remains the historical finding. It has been corrected in the current project implementation:

- The old held-out test set is no longer used for model selection.
- Nested 5-fold outer/inner stratified cross-validation is implemented in `train.py` and `src/evaluation.py`.
- Final model selection is based on inner-CV CKD recall, then macro F1, then accuracy.
- The final pipeline is fitted on all 397 cleaned records.
- The old 80-row holdout is retained only as a historical exploratory artifact.
- Model comparison and metadata are generated from the corrected executed training run.

The correction was executed on 2026-12-19. The nested outer comparison was regenerated in `reports/model_comparison.csv`, and the complete final pipeline was saved to `models/best_ckd_model.joblib`.

### Post-correction evaluation status

**PASS.** The corrected training run used 5-fold outer and 5-fold inner stratified cross-validation, with preprocessing inside the pipeline.

**PASS.** Outer-fold evaluation data was not used for inner model selection.

**PASS.** The final pipeline was fitted on all 397 cleaned records.

**PASS.** The original 80-row holdout is retained only as a historical exploratory artifact.

The corrected nested-CV comparison is:

| Model | Accuracy mean ± SD | Precision mean ± SD | Recall mean ± SD | F1 mean ± SD | Macro F1 mean ± SD | ROC-AUC mean ± SD |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| SVM | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Random Forest | 0.998 ± 0.006 | 0.996 ± 0.009 | 1.000 ± 0.000 | 0.998 ± 0.004 | 0.997 ± 0.006 | 1.000 ± 0.000 |
| Gradient Boosting | 0.990 ± 0.011 | 0.988 ± 0.018 | 0.996 ± 0.009 | 0.992 ± 0.008 | 0.989 ± 0.011 | 1.000 ± 0.000 |
| KNN | 0.975 ± 0.018 | 1.000 ± 0.000 | 0.960 ± 0.028 | 0.979 ± 0.015 | 0.974 ± 0.019 | 0.998 ± 0.005 |
| Decision Tree | 0.972 ± 0.016 | 0.976 ± 0.017 | 0.980 ± 0.020 | 0.978 ± 0.013 | 0.970 ± 0.017 | 0.970 ± 0.017 |

The complete nested model-selection procedure selected SVM in folds 1 and 4 and Logistic Regression in folds 2, 3, and 5. Its outer-test aggregate was 1.000 ± 0.000 for accuracy, CKD precision, CKD recall, CKD F1, macro F1, and ROC-AUC.

The full-dataset inner-CV procedure selected **Logistic Regression**. The final pipeline is not assigned an independent held-out test score.

**Audit scope:** Source code, saved pipeline, saved metadata, cleaned dataset, comparison artifacts, notebooks, and tests. No model retraining or project-file correction was performed.

**Audit summary:** No direct target-column leakage or exact train/test row overlap was found. Preprocessing is structurally contained in scikit-learn pipelines and the held-out split is independent. However, model selection is based on held-out test recall, and the saved Logistic Regression artifact does not reproduce the perfect metrics in `reports/model_comparison.csv` or `models/model_metadata.json`. This makes the reported perfect-performance claim unreliable and the final model-selection/evaluation protocol invalid.

## Executive Findings

| Area | Finding | Classification |
|---|---|---|
| Target leakage | `class` is removed before feature construction; no target-derived input column was found. | PASS |
| Preprocessing timing | Preprocessing is fitted by pipelines after the split, not globally before splitting. | PASS |
| Train/test separation | Stratified 317/80 split with no exact full-row or feature-row overlap. | PASS |
| Cross-validation | Cross-validation receives `X_train` and `y_train` only. | PASS |
| Test-set selection | The six model table is sorted and the first model is chosen using test recall. | FAIL |
| Saved pipeline preprocessing | Complete preprocessing is included in the pipeline and reused for prediction. | PASS |
| Recorded versus saved model metrics | Saved Logistic Regression predicts 3 false negatives and has 96.25% held-out accuracy, but artifacts report 100% accuracy, precision, recall, F1, and ROC-AUC. | FAIL |
| Dataset duplicates | No duplicate rows or duplicate feature-only rows remain in the cleaned 397-row dataset. | PASS |
| Suspicious feature relationships | Several features have strong legitimate-looking CKD associations, especially `hemo`, `pcv`, `sg`, and `rc`. No direct target duplicate/derived feature was found. | WARNING |
| Test coverage | Nine unit tests pass, but none verifies held-out metric correctness or the mismatch above. | WARNING |

## 1. Target Leakage

### Target removal

**PASS.** `train.py` constructs `X` with `X = cleaned.drop(columns=["class"])` and `y = cleaned["class"]` in [train.py](/home/sayed/main_work/smartQ/ckd_prediction/train.py:23). `class` is therefore not present in the input matrix.

The feature list in [model_metadata.json](/home/sayed/main_work/smartQ/ckd_prediction/models/model_metadata.json) contains 24 clinical features and no target or target-derived column. Rechecking the cleaned data produced:

- `X.shape = (397, 24)`
- `class in X.columns = False`
- All remaining columns are the original 24 clinical variables.

### Preprocessing fitted before splitting

**PASS.** The split occurs before preprocessor construction and fitting in [train.py](/home/sayed/main_work/smartQ/ckd_prediction/train.py:29):

1. `train_test_split(X, y, ...)`
2. `preprocessor = create_preprocessor(...)`
3. Models receive that preprocessor.

The preprocessor itself is a `ColumnTransformer` containing `SimpleImputer` and `StandardScaler` for numerical fields and `SimpleImputer` and `OneHotEncoder` for categorical fields in [preprocessing.py](/home/sayed/main_work/smartQ/ckd_prediction/src/preprocessing.py:15). These transformers are fitted when the pipeline is fitted, not on the complete dataset in a separate preprocessing step.

### Feature engineering

**PASS.** No derived target column or target-dependent feature calculation was found in `train.py`, `data_cleaning.py`, `preprocessing.py`, or `model_training.py`. Cleaning operations only replace missing markers, trim text, convert types, remove duplicates, and normalize target labels. The cleaning implementation is in [data_cleaning.py](/home/sayed/main_work/smartQ/ckd_prediction/src/data_cleaning.py:38).

## 2. Train/Test Separation

### Split

**PASS.** The split uses 20% test data, 80% training data, stratification, and seed 42 in [train.py](/home/sayed/main_work/smartQ/ckd_prediction/train.py:29).

Reproducing the same split without retraining or altering files gave:

| Set | Rows | CKD | Not CKD | CKD proportion |
|---|---:|---:|---:|---:|
| Training | 317 | 198 | 119 | 62.46% |
| Test | 80 | 50 | 30 | 62.50% |

This preserves the dataset's overall 62.47% CKD / 37.53% Not CKD proportion.

### Duplicate overlap

**PASS.** An exact normalized-row comparison of the training and test matrices found:

- Exact full-row overlap, including target: **0**
- Exact feature-only row overlap: **0**

The cleaned dataset itself has:

- Duplicate rows: **0**
- Duplicate feature-only rows: **0**

Therefore, there is no evidence of patient duplication across the holdout split.

### Cross-validation

**PASS.** `evaluate_model` uses `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` in [evaluation.py](/home/sayed/main_work/smartQ/ckd_prediction/src/evaluation.py:12). `cross_validate(model, X_train, y_train, cv=CV, ...)` in [evaluation.py](/home/sayed/main_work/smartQ/ckd_prediction/src/evaluation.py:16) receives training data only.

Because the pipeline is passed to `cross_validate`, scikit-learn clones and fits preprocessing separately inside each fold. The implementation also uses only `X_test` and `y_test` after cross-validation for held-out predictions.

### Test-set use

**FAIL.** Although no hyperparameter search was implemented, the test set was used to select the final model. [train.py](/home/sayed/main_work/smartQ/ckd_prediction/train.py:36) creates a comparison table and then chooses `best_name = comparison.iloc[0]["model"]`. [evaluation.py](/home/sayed/main_work/smartQ/ckd_prediction/src/evaluation.py:64) constructs the table sorted by `test_recall`.

This means every model was evaluated on the same held-out test set, and the model with the highest test recall was then selected before final saving. The test set did not remain independent of model selection.

## 3. Preprocessing

### Leakage prevention

**PASS.** Each model is built as a pipeline in [model_training.py](/home/sayed/main_work/smartQ/ckd_prediction/src/model_training.py:15). The pipeline structure is:

1. `preprocessor`
2. classifier

During cross-validation, scikit-learn clones and fits the pipeline on each training fold. During final fitting, it fits the pipeline on the 317-row training set. It does not fit a shared preprocessor against the complete 397-row dataset before splitting.

Numerical preprocessing:

- `SimpleImputer(strategy="median")`
- `StandardScaler()`

Categorical preprocessing:

- `SimpleImputer(strategy="most_frequent")`
- `OneHotEncoder(handle_unknown="ignore")`

These choices are implemented in [preprocessing.py](/home/sayed/main_work/smartQ/ckd_prediction/src/preprocessing.py:19).

### Prediction consistency

**PASS.** Individual and batch prediction pass raw feature frames directly to the saved pipeline. The saved pipeline applies the fitted preprocessing:

- Individual prediction: [prediction.py](/home/sayed/main_work/smartQ/ckd_prediction/src/prediction.py:25)
- Batch prediction: [prediction.py](/home/sayed/main_work/smartQ/ckd_prediction/src/prediction.py:38)

The pipeline, rather than separate application-side preprocessing, is saved to `models/best_ckd_model.joblib` in [train.py](/home/sayed/main_work/smartQ/ckd_prediction/train.py:43). Prediction uses exactly this same pipeline.

## 4. Evaluation

### Final-evaluation dataset

**PASS for split independence; FAIL for final artifact validity.**

The actual cleaned final dataset is 397 rows and 25 columns:

- 397 records
- 24 predictor features
- 1 target
- 317 training records
- 80 held-out test records

The processed file is [cleaned_ckd.csv](/home/sayed/main_work/smartQ/ckd_prediction/data/processed/cleaned_ckd.csv).

The held-out test set contains 50 CKD and 30 Not CKD records.

### Metrics from the saved Logistic Regression artifact

**FAIL.** Loading `models/best_ckd_model.joblib` and reproducing the same `train_test_split(..., random_seed=42)` produced the following confusion matrix:

Labels are rows for actual classes and columns for predicted classes:

| Actual \ Predicted | CKD | Not CKD |
|---|---:|---:|
| CKD | 47 | 3 |
| Not CKD | 0 | 30 |

Actual classification report from the saved pipeline:

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| CKD | 1.00 | 0.94 | 0.97 | 50 |
| Not CKD | 0.91 | 1.00 | 0.95 | 30 |
| Accuracy |  |  | 0.96 | 80 |
| Macro average | 0.95 | 0.97 | 0.96 | 80 |
| Weighted average | 0.97 | 0.96 | 0.96 | 80 |

The saved pipeline's held-out ROC-AUC was 1.0. The `probability`-based calculation is:

1. Convert `y_test` to binary `CKD = 1`, `Not CKD = 0`.
2. Locate the pipeline's `CKD` class index.
3. Use `predict_proba(X_test)[:, CKD_index]`.
4. Pass binary labels and CKD probabilities to `roc_auc_score`.

This is the method implemented in [evaluation.py](/home/sayed/main_work/smartQ/ckd_prediction/src/evaluation.py:34) and [train.py](/home/sayed/main_work/smartQ/ckd_prediction/train.py:94).

### Artifact inconsistency

**FAIL.** [model_comparison.csv](/home/sayed/main_work/smartQ/ckd_prediction/reports/model_comparison.csv) and [model_metadata.json](/home/sayed/main_work/smartQ/ckd_prediction/models/model_metadata.json) claim that Logistic Regression has:

- Test accuracy 1.000
- Test precision 1.000
- Test recall 1.000
- Test F1 1.000
- Test ROC-AUC 1.000

The saved Logistic Regression pipeline instead has:

- Test accuracy 0.9625
- Test precision for CKD 1.000
- Test recall for CKD 0.940
- Test F1 for CKD 0.9691
- Test ROC-AUC 1.000

This mismatch may be caused by stale or inconsistent generated artifacts. It cannot be explained by the same deterministic split and saved pipeline alone. The perfect logistic metrics in the artifacts must not be treated as verified.

### Held-out versus cross-validation metrics

- Cross-validation metrics in `model_comparison.csv` are averages across five training folds.
- The test metrics are calculated from `X_test` and `y_test` after fitting.
- The cross-validation run is training-only.
- The test-set metrics are independent of preprocessing fit and training fitting, but the test set was subsequently used to choose among models.
- The saved pipeline's actual test metrics are inconsistent with the reported table.

## 5. Model Comparison

### Actual comparison table

**WARNING / FAIL.** The exact values in [model_comparison.csv](/home/sayed/main_work/smartQ/ckd_prediction/reports/model_comparison.csv) are:

| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| Random Forest | 0.996875 | 0.995122 | 1.000000 | 0.997531 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| SVM | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| KNN | 0.965377 | 1.000000 | 0.944615 | 0.971357 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| Gradient Boosting | 0.984276 | 0.990244 | 0.984872 | 0.987464 | 0.975000 | 0.961538 | 1.000000 | 0.980392 | 1.000000 |
| Decision Tree | 0.977927 | 0.990244 | 0.990244 | 0.982200 | 0.937500 | 0.959184 | 0.940000 | 0.949495 | 0.936667 |

There is a transcription/consistency defect in the table row shown above: `Decision Tree CV Precision` in the CSV is `0.9902439024390244`, while the table is copied exactly from the file.

### Selection method

**FAIL.** Logistic Regression is selected by sorting the table in descending test recall in [evaluation.py](/home/sayed/main_work/smartQ/ckd_prediction/src/evaluation.py:64) and taking the first row. It is not selected by cross-validation recall alone.

Several models are tied at test recall 1.0 in the recorded table. Sorting is stable in input order, so Logistic Regression may be chosen based on table order rather than a formal tie-breaker:

1. Logistic Regression
2. Random Forest
3. SVM
4. KNN
5. Gradient Boosting

Only all exact test and cross-validation metrics can establish an appropriate final model. There is no evidence of hyperparameter tuning, but test-based model selection still invalidates the held-out test as a pure final generalization estimate.

## 6. Dataset Inspection

### Target and data dimensions

**PASS.** Re-loading the source ARFF yielded 397 records and 25 columns, not 400 records. The accompanying `chronic_kidney_disease.info.txt` says 400 records, but the actual full ARFF used by the project contains 397 data rows.

Actual target distributions:

- Source and cleaned: 248 CKD
- Source and cleaned: 149 Not CKD
- No missing target values
- Target source values: `ckd`, `notckd`
- Cleaned target values: `CKD`, `Not CKD`

The target is verified in [data_cleaning.py](/home/sayed/main_work/smartQ/ckd_prediction/src/data_cleaning.py:43).

### Suspicious feature relationships

**WARNING.** Several features have strong associations with target status:

| Feature | Association measure |
|---|---|
| Hemoglobin (`hemo`) | Signed correlation with CKD indicator approximately -0.774; directionless AUC approximately 0.972 |
| Packed cell volume (`pcv`) | Signed correlation approximately -0.749; directionless AUC approximately 0.957 |
| Specific gravity (`sg`) | Signed correlation approximately -0.732; directionless AUC approximately 0.921 |
| Red blood cell count (`rc`) | Signed correlation approximately -0.709; directionless AUC approximately 0.931 |
| Albumin (`al`) | Signed correlation approximately +0.628; directionless AUC approximately 0.872 |

Many categorical variables also show nearly perfect category-to-target patterns, including hypertension, diabetes mellitus, appetite, pedal edema, and anemia. These are plausible CKD clinical indicators, not proof of leakage, but they explain why the task is unusually separable.

One important limitation is that missing values are unusually informative in this source. Categorical missingness is included by the imputer and can correlate with class patterns. This is not target leakage, but it is a distribution and missingness concern.

### Duplicate and suspicious records

**PASS.** The cleaned file contains no exact duplicate rows and no duplicate feature-only rows. The source full ARFF also contained no exact duplicates and no duplicate feature-only rows after parsing.

**WARNING.** The 397-row source is smaller than its historical text metadata's stated 400 records. The ARFF metadata inconsistency should be documented. The sample is historical and may contain population, selection, and missingness patterns that do not transfer.

## 7. Testing

The full suite reports 9 passed tests. The collected tests are listed below.

### `test_app_data_handling.py`

1. **`test_iris_csv_loading`** — PASS coverage:
   - Loads `data/external_test/iris.csv`.
   - Checks 150 rows and 5 columns.
   - Checks that `sepal_length` exists.
   - It does not verify all general-purpose app pages or CKD model separation.

2. **`test_excel_loading`** — PASS coverage:
   - Creates a temporary Excel file.
   - Checks read-back equality.
   - Checks `load_supported_dataset` dispatch for `.xlsx`.
   - It does not test a real malformed workbook or Streamlit upload.

3. **`test_unsupported_extension`** — PASS coverage:
   - Creates a `.txt` file.
   - Requires `load_supported_dataset` to raise `ValueError`.
   - It does not test unsupported MIME types or streamed upload objects.

### `test_data_cleaning.py`

4. **`test_replace_and_trim`** — PASS coverage:
   - Trims text.
   - Replaces `?` with missing values.
   - Checks a numeric missing marker.
   - It uses synthetic data and does not verify the full CKD cleaning pipeline.

5. **`test_missing_report_and_types`** — PASS coverage:
   - Counts one missing value.
   - Separates numeric and categorical columns.
   - It does not verify missing percentages, duplicates, or imputer leakage.

6. **`test_clean_ckd_normalizes_target`** — PASS coverage:
   - Normalizes `ckd`/`notckd` to display labels.
   - It is not a full cleaned-dataset or duplicate-removal test.

### `test_prediction.py`

7. **`test_model_loading_and_prediction`** — PASS coverage:
   - Loads the saved joblib pipeline.
   - Predicts one cleaned-row feature vector.
   - Checks the result belongs to `{CKD, Not CKD}`.
   - It does not verify 80-row test metrics, held-out accuracy, or against-held-out expectations.

8. **`test_incompatible_schema`** — PASS coverage:
   - Supplies a frame with one unrelated column.
   - Verifies `predict_batch` raises a missing-required-columns error.
   - It does not test extra columns independently, malformed values, or individual input ranges.

### `test_preprocessing.py`

9. **`test_feature_type_and_preprocessor_creation`** — PASS coverage:
   - Identifies one synthetic numeric and one synthetic categorical feature.
   - Confirms preprocessor construction.
   - It does not verify that pipeline fit statistics come only from training folds or that model predictions use preprocessing.

**Testing limitation:** None of the nine tests checks:

- Exact train/test overlap
- Cross-validation folding
- `X_train`-only preprocessing fit
- Test-set model selection
- Final held-out metric calculation
- Consistency between saved pipeline and `model_comparison.csv`
- The reported perfect Logistic Regression scores

## ROC-AUC and perfect accuracy explanation

The ROC-AUC is threshold-independent. It evaluates ranking by predicted probability and can be 1.0 while default-threshold accuracy is less than 100%.

In this audit, the saved Logistic Regression pipeline has ROC-AUC 1.0 but 96.25% default-threshold accuracy: it ranks every CKD case above every Not CKD case, but 3 CKD cases have probabilities below the model's default 0.5 threshold.

The 100% classification metrics in the saved CSV are not reproduced by the currently saved pipeline. Strong feature separation and the sample's clinical patterns are plausible explanations for high and perfect ROC-AUC ranking, but no scientific conclusion can be drawn from the inconsistent artifacts.

## Overall Verdict

# Invalid evaluation

The implementation does not show target leakage, exact record overlap, or preprocessing leakage. The train/test split, pipeline structure, and training-only cross-validation are technically sound.

The final evidence is invalidated by:

1. Model selection using the held-out test set rather than validation/CV-only model selection.
2. Reproducibility inconsistency: the saved Logistic Regression pipeline returns 96.25% test accuracy and 3 false negatives, while [model_comparison.csv](/home/sayed/main_work/smartQ/ckd_prediction/reports/model_comparison.csv) and [model_metadata.json](/home/sayed/main_work/smartQ/ckd_prediction/models/model_metadata.json) report 100% test classification metrics.
3. No test covers this artifact consistency or the final held-out metric calculation.

The project should be classified as **Invalid evaluation**, not as proven target leakage or a scientifically valid perfect-performance claim.
