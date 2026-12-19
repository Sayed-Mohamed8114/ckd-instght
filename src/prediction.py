from pathlib import Path
import joblib
import pandas as pd


def load_model(path: str | Path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


def validate_prediction_schema(input_df: pd.DataFrame, required_columns: list) -> list:
    missing = [column for column in required_columns if column not in input_df.columns]
    extra = [column for column in input_df.columns if column not in required_columns]
    if missing:
        raise ValueError(f"Missing required CKD columns: {', '.join(missing)}")
    if extra:
        raise ValueError(f"Unexpected columns for CKD prediction: {', '.join(extra)}")
    return []


def predict_individual(model, input_values: dict):
    frame = pd.DataFrame([input_values])
    prediction = model.predict(frame)[0]
    probabilities = model.predict_proba(frame)[0] if hasattr(model, "predict_proba") else None
    class_probabilities = None
    if probabilities is not None:
        class_probabilities = {
            str(label): float(probability)
            for label, probability in zip(model.classes_, probabilities)
        }
    return str(prediction), class_probabilities


def predict_batch(model, input_df: pd.DataFrame, required_columns: list):
    validate_prediction_schema(input_df, required_columns)
    predictions = model.predict(input_df[required_columns])
    output = input_df.copy()
    output["predicted_class"] = predictions
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_df[required_columns])
        for index, label in enumerate(model.classes_):
            output[f"probability_{label}"] = probabilities[:, index]
    return output
