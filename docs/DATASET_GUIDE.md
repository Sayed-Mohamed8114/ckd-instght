# Dataset Guide

## Chronic Kidney Disease dataset

- **Purpose:** Binary educational classification of CKD versus Not CKD from clinical and laboratory features.
- **Official UCI page:** https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease
- **Direct download:** https://archive.ics.uci.edu/static/public/336/chronic+kidney+disease.zip
- **Attribution:** L. Jerlin Rubini, P. Soundarapandian, and Eswaran, accessed through the UCI Machine Learning Repository.
- **Actual downloaded project data:** 397 records and 25 columns after removing duplicate rows; the full source has 400 source records and 25 attributes.
- **Original storage:** `data/raw/chronic_kidney_disease/chronic_kidney_disease.zip`
- **Processed storage:** `data/processed/cleaned_ckd.csv`

The source ARFF files are stored in `data/raw/chronic_kidney_disease/Chronic_Kidney_Disease/`. The full ARFF has 400 records. Cleaning replaced `?` and inconsistent whitespace representations with missing values and removed 3 duplicate records.

### Feature definitions

| Feature | Meaning |
|---|---|
| age | Age in years |
| bp | Blood pressure in mm/Hg |
| sg | Specific gravity: 1.005, 1.010, 1.015, 1.020, or 1.025 |
| al | Albumin level: 0-5 |
| su | Sugar level: 0-5 |
| rbc | Red blood cells: normal or abnormal |
| pc | Pus cell: normal or abnormal |
| pcc | Pus cell clumps: present or notpresent |
| ba | Bacteria: present or notpresent |
| bgr | Blood glucose random in mg/dl |
| bu | Blood urea |
| sc | Serum creatinine |
| sod | Sodium in mEq/L |
| pot | Potassium in mEq/L |
| hemo | Hemoglobin in g/dl |
| pcv | Packed cell volume |
| wc | White blood cell count in cells/cumm |
| rc | Red blood cell count in millions/cmm |
| htn | Hypertension: yes or no |
| dm | Diabetes mellitus: yes or no |
| cad | Coronary artery disease: yes or no |
| appet | Appetite: good or poor |
| pe | Pedal edema: yes or no |
| ane | Anemia: yes or no |
| class | Target: CKD or Not CKD |

The numerical feature set used by the pipeline contains age, bp, sg, al, su, bgr, bu, sc, sod, pot, hemo, pcv, wc, and rc. The remaining 10 predictors are categorical.

Missing values are denoted by `?` in the source and may also include blank or whitespace strings. The project preserves missing values through cleaning, then imputes numerical features with training-data medians and categorical features with training-data most-frequent values. Target distribution in the cleaned data is 250 CKD and 147 Not CKD records.

Limitations include a small, historical dataset, missing values, possible selection bias, no temporal validation, and no clinical calibration. It is appropriate for demonstrating data science and machine learning but not for medical diagnosis.

## Iris dataset

- **Official UCI page:** https://archive.ics.uci.edu/dataset/53/iris
- **Direct download:** https://archive.ics.uci.edu/static/public/53/iris.zip
- **Original storage:** `data/raw/iris.zip`
- **Working CSV:** `data/external_test/iris.csv`

Iris contains 150 records and 5 columns: sepal length, sepal width, petal length, petal width, and class. It is used only to verify general-purpose CSV upload, cleaning, statistics, filtering, and visualization. It is not used to train or inform the CKD model, and a CKD model must never be applied to it.
