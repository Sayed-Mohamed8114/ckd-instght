import pandas as pd
from src.data_cleaning import replace_missing_markers, trim_text, clean_ckd_dataset
from src.data_cleaning import missing_value_report, identify_column_types


def test_replace_and_trim():
    df = pd.DataFrame({"category": [" normal ", "?", "abnormal"], "number": ["1", "?", "3"]})
    cleaned = replace_missing_markers(trim_text(df), ["?", ""])
    assert cleaned["category"].iloc[0] == "normal"
    assert pd.isna(cleaned.loc[1, "category"])
    assert pd.isna(cleaned.loc[1, "number"])


def test_missing_report_and_types():
    df = pd.DataFrame({"age": [30, None], "gender": ["male", "female"]})
    report = missing_value_report(df)
    assert report.loc["age", "missing_count"] == 1
    numerical, categorical = identify_column_types(df)
    assert numerical == ["age"]
    assert categorical == ["gender"]


def test_clean_ckd_normalizes_target():
    df = pd.DataFrame({
        "age": [" 40", "50"],
        "class": ["ckd", "notckd"],
    })
    cleaned = clean_ckd_dataset(df)
    assert cleaned["class"].tolist() == ["CKD", "Not CKD"]
