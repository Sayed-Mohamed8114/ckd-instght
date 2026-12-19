import pandas as pd

# How many patient and the numerical features and so on 
def dataset_summary(df: pd.DataFrame) -> dict:
    numerical, categorical = _column_types(df)
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numerical_features": len(numerical),
        "categorical_features": len(categorical),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def _column_types(df: pd.DataFrame):
    numerical = df.select_dtypes(include=["number"]).columns.tolist()
    categorical = [column for column in df.columns if column not in numerical]
    return numerical, categorical

# the avg for the age to get the ckd or not
def descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    return df.describe(include="all").transpose()

# the categories of the patient 
# how many ckd and not ckd 
def frequency_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    if column not in df:
        raise ValueError(f"Column '{column}' was not found.")
    counts = df[column].value_counts(dropna=False)
    percentages = df[column].value_counts(dropna=False, normalize=True).mul(100).round(2)
    return pd.DataFrame({"count": counts, "percentage": percentages})

# how the attributes in the data can be different between the patients
def group_summary(df: pd.DataFrame, group_column: str, value_column: str, operation: str = "mean") -> pd.DataFrame:
    if group_column not in df or value_column not in df:
        raise ValueError("Both group and value columns must exist in the dataset.")
    operation_map = {"mean": "mean", "median": "median", "count": "count", "sum": "sum", "std": "std"}
    if operation not in operation_map:
        raise ValueError(f"Unsupported operation: {operation}")
    return df.groupby(group_column, dropna=False)[value_column].agg(operation_map[operation]).reset_index()


