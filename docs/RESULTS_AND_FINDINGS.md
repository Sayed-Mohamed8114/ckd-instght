# Results and Findings

## Dataset

- Cleaned records: 397
- Predictor columns: 24
- Numerical predictors: 14
- Categorical predictors: 10
- Target classes: CKD and Not CKD
- Target distribution: 248 CKD and 149 Not CKD

## Corrected evaluation

The original test-based model selection was corrected. The project now uses nested stratified 5-fold outer cross-validation and 5-fold inner cross-validation. Inner-CV selection prioritizes CKD recall, then macro F1, then accuracy. Preprocessing remains inside each pipeline and is fitted only on fold-training data.

The final algorithm is selected on the full 397-record dataset using inner cross-validation and then fitted on all 397 records. It does not receive a separate independent test estimate.

## Nested model-selection estimate

In each of five outer folds, inner CV selected exactly one model using CKD recall, then macro F1, then accuracy. The selected model was fitted on that fold's complete outer-training partition and evaluated only on its outer-test partition.

Actual outer-fold selections:

| Fold | Selected model |
|---|---|
| 1 | SVM |
| 2 | Logistic Regression |
| 3 | Logistic Regression |
| 4 | SVM |
| 5 | Logistic Regression |

Selection frequency:

- Logistic Regression: 3 folds
- SVM: 2 folds
- Decision Tree: 0 folds
- Random Forest: 0 folds
- KNN: 0 folds
- Gradient Boosting: 0 folds

Nested procedure aggregate:

| Accuracy | CKD Precision | CKD Recall | CKD F1 | Macro F1 | ROC-AUC |
|---:|---:|---:|---:|---:|---:|
| 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |

## Fixed-algorithm outer-CV comparison

This separate table fixes an algorithm for every outer fold and does not estimate nested model selection.

| Model | Accuracy mean ± SD | Precision mean ± SD | Recall mean ± SD | F1 mean ± SD | Macro F1 mean ± SD | ROC-AUC mean ± SD |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| SVM | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Random Forest | 0.998 ± 0.006 | 0.996 ± 0.009 | 1.000 ± 0.000 | 0.998 ± 0.004 | 0.997 ± 0.006 | 1.000 ± 0.000 |
| Gradient Boosting | 0.990 ± 0.011 | 0.988 ± 0.018 | 0.996 ± 0.009 | 0.992 ± 0.008 | 0.989 ± 0.011 | 1.000 ± 0.000 |
| KNN | 0.975 ± 0.018 | 1.000 ± 0.000 | 0.960 ± 0.028 | 0.979 ± 0.015 | 0.974 ± 0.019 | 0.998 ± 0.005 |
| Decision Tree | 0.972 ± 0.016 | 0.976 ± 0.017 | 0.980 ± 0.020 | 0.978 ± 0.013 | 0.970 ± 0.017 | 0.970 ± 0.017 |

## Full-dataset inner-CV selection

The full-dataset inner-CV procedure chose **Logistic Regression**. This differs from the outer-fold selection pattern because it uses all 397 records for inner-CV model selection.

The selected final pipeline is Logistic Regression with median imputation, standard scaling, most-frequent categorical imputation, and one-hot encoding. It was trained on all 397 cleaned records.

## Historical holdout

The original stratified 80-row holdout was 317 training rows and 80 test rows. It is retained in `reports/historical_holdout_results.csv` only as an exploratory historical artifact.

- Logistic Regression: 1.000 accuracy and recall
- SVM: 1.000 accuracy and recall
- Random Forest: 1.000 accuracy and recall
- KNN: 1.000 accuracy and recall
- Gradient Boosting: 0.975 accuracy, 1.000 recall
- Decision Tree: 0.9375 accuracy, 0.940 recall

These values are not a final independent estimate and must not be presented as unbiased generalization performance.

## Interpretation and limitations

The corrected analysis produces high performance, but the small and historical dataset remains separable and may not represent external clinical populations. The source may contain missingness and selection patterns associated with class status. Nested CV reduces model-selection optimism, but it does not establish clinical validity, calibration, or external generalization.
