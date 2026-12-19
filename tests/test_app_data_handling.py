from pathlib import Path
import pandas as pd
from src.data_loader import load_csv, load_excel, load_supported_dataset


ROOT = Path(__file__).resolve().parents[1]


def test_iris_csv_loading():
    iris = load_csv(ROOT / "data/external_test/iris.csv")
    assert iris.shape == (150, 5)
    assert "sepal_length" in iris.columns


def test_excel_loading(tmp_path):
    frame = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    path = tmp_path / "sample.xlsx"
    frame.to_excel(path, index=False)
    loaded = load_excel(path)
    assert loaded.equals(frame)
    assert load_supported_dataset(path).equals(frame)


def test_unsupported_extension(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    try:
        load_supported_dataset(path)
        assert False
    except ValueError:
        assert True
