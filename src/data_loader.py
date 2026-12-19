from pathlib import Path
from typing import Tuple
import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def load_ckd_arff(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CKD ARFF file not found: {path}")
    # for the names of the columns
    attributes = []
    # the rows in the data
    data_rows = []
    # are we reach the data part or not
    in_data = False
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("%"):
                continue
            lower = line.lower()
            if lower.startswith("@attribute"):
                parts = line.split(None, 2)
                if len(parts) >= 2:
                    name = parts[1].strip().strip("'\"")
                    attributes.append(name)
            elif lower == "@data":
                in_data = True
            elif in_data:
                values = next(__import__("csv").reader([raw_line]))
                if len(values) == len(attributes):
                    data_rows.append([value.strip() for value in values])
    df = pd.DataFrame(data_rows, columns=attributes)
    df = df.replace("?", pd.NA)
    for column in df.select_dtypes(include=["object"]).columns:
        df[column] = df[column].map(
            lambda value: value.decode("utf-8").strip() if isinstance(value, bytes) else str(value).strip()
        )
    df = df.rename(columns={"wbcc": "wc", "rbcc": "rc"})
    return df


def load_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("CSV loading requires a .csv file.")
    try:
        return pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Unable to read CSV file: {exc}") from exc


def load_excel(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() not in {".xlsx", ".xls"}:
        raise ValueError("Excel loading requires an .xlsx or .xls file.")
    try:
        return pd.read_excel(path)
    except Exception as exc:
        raise ValueError(f"Unable to read Excel file: {exc}") from exc


def load_supported_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return load_csv(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return load_excel(path)
    raise ValueError(
        f"Unsupported file type '{path.suffix}'. Use one of: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )


def inspect_uploaded_file(filename: str) -> Tuple[str, str]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        return "csv", suffix
    if suffix in {".xlsx", ".xls"}:
        return "excel", suffix
    raise ValueError("Unsupported upload. Please use a CSV or Excel (.xlsx/.xls) file.")
