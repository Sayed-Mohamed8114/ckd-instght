import pandas as pd
from src.preprocessing import split_feature_types, create_preprocessor


def test_feature_type_and_preprocessor_creation():
    df = pd.DataFrame({
        "age": [20, 30],
        "gender": ["male", "female"],
        "class": ["CKD", "Not CKD"],
    })
    numerical, categorical = split_feature_types(df, "class")
    assert numerical == ["age"]
    assert categorical == ["gender"]
    preprocessor = create_preprocessor(numerical, categorical)
    assert preprocessor is not None
