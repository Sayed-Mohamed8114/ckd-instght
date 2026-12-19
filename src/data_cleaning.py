import pandas as pd
from pandas.api.types import is_numeric_dtype


MISSING_MARKERS = ("?", "na", "n/a", "null", "none", "", "  ")


def replace_missing_markers(df: pd.DataFrame, markers=None) -> pd.DataFrame:
    result = df.copy()
    markers = MISSING_MARKERS if markers is None else tuple(markers)
    return result.replace(list(markers), pd.NA)


def trim_text(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for column in result.select_dtypes(include=["object", "string"]).columns:
        result[column] = result[column].apply(
            lambda value: value.strip() if isinstance(value, str) else value
        )
    return result


def convert_selected_columns(df: pd.DataFrame, conversions: dict) -> pd.DataFrame:
    result = df.copy()
    for column, data_type in conversions.items():
        if column not in result:
            continue
        if data_type == "numeric":
            result[column] = pd.to_numeric(result[column], errors="coerce")
        elif data_type == "category":
            result[column] = result[column].astype("category")
        elif data_type == "datetime":
            result[column] = pd.to_datetime(result[column], errors="coerce")
    return result


def clean_ckd_dataset(df: pd.DataFrame) -> pd.DataFrame:
    result = replace_missing_markers(df)
    result = trim_text(result)
    numeric_columns = [
        "age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo",
        "pcv", "wc", "rc", "sg", "al", "su",
    ]
    conversions = {column: "numeric" for column in numeric_columns if column in result}
    result = convert_selected_columns(result, conversions)
    result = result.drop_duplicates()
    if "class" in result:
        result["class"] = result["class"].replace({"ckd": "CKD", "notckd": "Not CKD"})
    return result


def identify_column_types(df: pd.DataFrame):
    numerical = [column for column in df.columns if is_numeric_dtype(df[column])]
    categorical = [column for column in df.columns if column not in numerical]
    return numerical, categorical


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    counts = df.isna().sum()
    percentages = df.isna().mean().mul(100).round(2)
    return pd.DataFrame({"missing_count": counts, "missing_percentage": percentages}).sort_values(
        "missing_count", ascending=False
    )


def handle_missing_values(
    df: pd.DataFrame,
    numerical_strategy: str = "median",
    categorical_strategy: str = "most_frequent",
    selected_columns=None,
) -> pd.DataFrame:
    result = df.copy()
    columns = list(result.columns) if selected_columns is None else list(selected_columns)
    numerical, categorical = identify_column_types(result)
    numerical = [column for column in numerical if column in columns]
    categorical = [column for column in categorical if column in columns]
    for column in numerical:
        if numerical_strategy == "median":
            result[column] = result[column].fillna(result[column].median())
        elif numerical_strategy == "mean":
            result[column] = result[column].fillna(result[column].mean())
        elif numerical_strategy == "drop":
            result = result.dropna(subset=[column])
        elif numerical_strategy == "constant":
            result[column] = result[column].fillna(0)
    for column in categorical:
        if categorical_strategy == "most_frequent":
            mode = result[column].mode(dropna=True)
            if not mode.empty:
                result[column] = result[column].fillna(mode.iloc[0])
        elif categorical_strategy == "drop":
            result = result.dropna(subset=[column])
        elif categorical_strategy == "constant":
            result[column] = result[column].fillna("Unknown")
    return result
