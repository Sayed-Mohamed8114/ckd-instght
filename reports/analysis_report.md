# CKD Insight Analysis Report

## Evaluation methodology

The project uses nested stratified 5-fold cross-validation: five outer folds estimate generalization and five inner folds perform model selection. The primary selection metric is CKD recall, followed by macro F1 and accuracy. Imputation, scaling, and encoding are inside the pipelines and fitted only on fold-training data.

## Nested-CV results

The actual mean outer-fold results are stored in `reports/model_comparison.csv`. The complete standard-deviation values are reported there as well.

The complete nested model-selection procedure achieved 1.000 ± 0.000 for accuracy, CKD precision, CKD recall, CKD F1, macro F1, and ROC-AUC. Fold selections were Logistic Regression in folds 2, 3, and 5, and SVM in folds 1 and 4.

The fixed-algorithm outer-CV comparison is stored separately in `reports/model_comparison.csv`.

Selected final algorithm: **Logistic Regression**.

The final SVM pipeline was fitted on all 397 cleaned records. No independent test score is claimed for this complete-dataset model.

## Historical holdout

The old 317/80 split is retained only as a historical exploratory comparison in `reports/historical_holdout_results.csv`. It was previously used for model comparison and therefore is not an unbiased final test estimate.

## Limitations

High nested-CV performance does not establish clinical validity or calibration. The historical source is small and may not generalize to external populations.
