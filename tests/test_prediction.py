from pathlib import Path
import pandas as pd
from src.prediction import load_model, validate_prediction_schema, predict_batch


ROOT = Path(__file__).resolve().parents[1]


def test_model_loading_and_prediction():
    model = load_model(ROOT / "models/best_ckd_model.joblib")
    cleaned = pd.read_csv(ROOT / "data/processed/cleaned_ckd.csv")
    features = cleaned.drop(columns=["class"]).iloc[[0]]
    prediction = model.predict(features)[0]
    assert prediction in {"CKD", "Not CKD"}


def test_incompatible_schema():
    model = load_model(ROOT / "models/best_ckd_model.joblib")
    wrong = pd.DataFrame({"not_a_ckd_feature": [1]})
    required = pd.read_csv(ROOT / "data/processed/cleaned_ckd.csv").columns.drop("class").tolist()
    try:
        predict_batch(model, wrong, required)
        assert False, "Incompatible schema should raise"
    except ValueError as exc:
        assert "Missing required CKD columns" in str(exc)
