# Methodology

## Problem and objectives

The task is binary classification: CKD versus Not CKD. The project measures and compares standard classifiers while providing an interactive educational interface.

## Dataset and cleaning

The source ZIP was downloaded from UCI and extracted locally. The full ARFF was parsed into a Pandas table. `?` and whitespace representations were replaced with missing values. Text was trimmed and numeric fields were coerced to numeric types. The source target labels were normalized to `CKD` and `Not CKD`; 3 duplicate rows were removed.

## EDA

The project reports dimensions, types, missing values, duplicate records, distributions, descriptive statistics, target balance, histograms, box plots, categorical frequencies, scatter relationships, and numerical correlation.

## Preprocessing

The 24 predictors were split into 14 numerical and 10 categorical features. The project performs a 80/20 stratified train/test split with seed 42 before fitting preprocessing. Each model pipeline imputes numerical values by training median, scales them, imputes categorical values by training most-frequent value, and applies one-hot encoding with unknown-category support.

## Models

The project evaluates Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors, SVM, and Gradient Boosting. Cross-validation uses consistent five-fold stratified splits on training data only.

## Metrics

Accuracy, precision, recall, F1, confusion matrix, ROC-AUC, and classification report are used. Recall is emphasized for the educational screening context because false negatives are especially important, although the held-out data is limited and cannot establish clinical validity.

## Selection and reproducibility

The corrected primary evaluation is nested stratified cross-validation:

- 5 outer folds estimate generalization for each of the six fixed algorithms.
- 5 inner folds on each outer training partition or on the full dataset select between algorithms.
- Inner selection uses CKD recall first, macro F1 second, and accuracy as a tie-breaker.
- Preprocessing is cloned and fitted only within each training fold.
- The outer-test partition is never used for inner model selection.

After inner-CV model selection on the complete 397-record dataset, the chosen algorithm is fitted on all available records and saved as the final complete pipeline. It has no independent test score. The nested outer-fold metrics are the main generalization estimate.

For the nested model-selection estimate, exactly one algorithm is selected in each outer-training partition. That selected algorithm is fitted on the complete outer-training partition and evaluated only on the corresponding outer-test partition. The five outer-fold metrics are then aggregated.

`reports/model_comparison.csv` is a separate fixed-algorithm outer-CV table. It does not represent the performance of the complete model-selection procedure. `reports/nested_cv_selection_results.csv` and `reports/nested_cv_fold_selections.csv` contain the procedure estimate and fold selections.

The original 80-row holdout is explicitly historical. It was previously inspected and is not used for final model selection or claimed as an unbiased final estimate. Fixed seed 42, saved pipelines, metadata, and CSV artifacts ensure reproducibility.

## Limitations

The 397-row cleaned sample is small and may not represent all populations. The source does not support temporal or external validation, and perfect observed test performance may indicate a separable feature pattern rather than generalization to real clinical practice.
