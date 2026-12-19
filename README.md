# CKD Insight

CKD Insight is a complete local Streamlit application for chronic kidney disease data analysis and educational binary prediction. It includes general-purpose CSV/Excel analysis and a fixed-schema CKD prediction pipeline.

## Features

- UCI CKD data download and cleaning
- Reusable data science modules
- Four executed Jupyter notebooks
- Six classifiers compared with nested 5-fold outer/inner cross-validation
- Interactive Streamlit analysis and prediction pages
- CSV/Excel upload and export
- Iris dataset testing support
- Automated Pytest suite

## Ubuntu setup

```bash
cd ckd_prediction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Reproduce training

```bash
python train.py
```

Training executes nested 5-fold outer and inner stratified cross-validation, then fits the selected algorithm on all 397 cleaned records.

The nested report evaluates only the inner-CV-selected model in each outer fold. `reports/model_comparison.csv` is a separate fixed-algorithm outer-CV comparison, not the model-selection procedure estimate.

## Execute notebooks

```bash
jupyter nbconvert --to notebook --execute notebooks/01_data_understanding.ipynb --output 01_data_understanding.ipynb --ExecutePreprocessor.timeout=600
jupyter nbconvert --to notebook --execute notebooks/02_data_cleaning_and_eda.ipynb --output 02_data_cleaning_and_eda.ipynb --ExecutePreprocessor.timeout=600
jupyter nbconvert --to notebook --execute notebooks/03_data_preprocessing.ipynb --output 03_data_preprocessing.ipynb --ExecutePreprocessor.timeout=600
jupyter nbconvert --to notebook --execute notebooks/04_machine_learning_and_evaluation.ipynb --output 04_machine_learning_and_evaluation.ipynb --ExecutePreprocessor.timeout=600
```

## Run Streamlit

```bash
streamlit run app.py
```

Open the URL printed by Streamlit, typically `http://localhost:8501`.

## Tests

```bash
pytest -q
```

## Prediction

Use the CKD Prediction page for individual values or upload a CSV containing exactly the 24 feature columns shown in `models/model_metadata.json`. The Iris dataset is for general-purpose exploration only and must not be used for CKD prediction.

## Dataset sources

- CKD: https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease
- Iris: https://archive.ics.uci.edu/dataset/53/iris

The system is educational and not a medical diagnosis or clinical decision-support tool.
