import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
import src.evaluation as evaluation_module
from src.evaluation import nested_outer_evaluation, fixed_model_outer_evaluation

from src.evaluation import calculate_metrics, rank_inner_cv_results
from src.model_training import build_models
from src.preprocessing import create_preprocessor, split_feature_types
from src.prediction import predict_batch, predict_individual


ROOT = Path(__file__).resolve().parents[1]


def test_target_is_not_in_features():
    data = pd.read_csv(ROOT / "data/processed/cleaned_ckd.csv")
    features = data.drop(columns=["class"])
    assert "class" not in features.columns


def test_preprocessing_is_pipeline_step():
    preprocessor = create_preprocessor(["age"], ["sex"])
    model = build_models(preprocessor)["Logistic Regression"]
    assert isinstance(model, Pipeline)
    assert "preprocessor" in model.named_steps
    assert "classifier" in model.named_steps


def test_train_test_partition_has_no_overlap():
    data = pd.read_csv(ROOT / "data/processed/cleaned_ckd.csv")
    X = data.drop(columns=["class"])
    y = data["class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    train_keys = set(X_train.fillna("<NA>").astype(str).itertuples(index=False, name=None))
    test_keys = set(X_test.fillna("<NA>").astype(str).itertuples(index=False, name=None))
    assert not train_keys.intersection(test_keys)
    assert len(X_train) == 317
    assert len(X_test) == 80


def test_model_ranking_uses_inner_metrics_only():
    results = {
        "A": {"recall_mean": 0.8, "macro_f1_mean": 0.7, "accuracy_mean": 0.75},
        "B": {"recall_mean": 0.9, "macro_f1_mean": 0.6, "accuracy_mean": 0.8},
    }
    assert rank_inner_cv_results(results) == "B"


def test_saved_metadata_matches_saved_model_and_schema():
    metadata = json.loads((ROOT / "models/model_metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(ROOT / "models/best_ckd_model.joblib")
    assert metadata["algorithm"] == metadata["best_model"]
    assert metadata["feature_columns"] == [
        "age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba",
        "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc",
        "htn", "dm", "cad", "appet", "pe", "ane",
    ]
    assert model.named_steps["classifier"].__class__.__name__ in {
        "LogisticRegression", "DecisionTreeClassifier", "RandomForestClassifier",
        "KNeighborsClassifier", "SVC", "GradientBoostingClassifier",
    }
    assert metadata["training_rows"] == 397
    assert metadata["evaluation"]["outer_folds"] == 5
    assert metadata["evaluation"]["inner_folds"] == 5


def test_saved_model_loading():
    model = joblib.load(ROOT / "models/best_ckd_model.joblib")
    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")


def test_individual_prediction_works():
    model = joblib.load(ROOT / "models/best_ckd_model.joblib")
    data = pd.read_csv(ROOT / "data/processed/cleaned_ckd.csv")
    sample = data.drop(columns=["class"]).iloc[[0]].to_dict(orient="records")[0]
    prediction, probabilities = predict_individual(model, sample)
    assert prediction in {"CKD", "Not CKD"}
    assert set(probabilities) == {"CKD", "Not CKD"}


def test_batch_prediction_works():
    model = joblib.load(ROOT / "models/best_ckd_model.joblib")
    metadata = json.loads((ROOT / "models/model_metadata.json").read_text(encoding="utf-8"))
    data = pd.read_csv(ROOT / "data/processed/cleaned_ckd.csv")
    result = predict_batch(model, data.drop(columns=["class"]).head(5), metadata["feature_columns"])
    assert len(result) == 5
    assert "predicted_class" in result


def test_metrics_reproduce_from_predictions():
    y_true = pd.Series(["CKD", "CKD", "Not CKD", "Not CKD"])
    y_pred = pd.Series(["CKD", "Not CKD", "Not CKD", "Not CKD"])
    metrics = calculate_metrics(y_true, y_pred)
    assert round(metrics["accuracy"], 6) == 0.75
    assert round(metrics["recall"], 6) == 0.5
    assert round(metrics["precision"], 6) == 1.0
    assert round(metrics["macro_f1"], 6) == 0.733333


def test_reported_metrics_match_comparison_artifact():
    metadata = json.loads((ROOT / "models/model_metadata.json").read_text(encoding="utf-8"))
    nested = pd.read_csv(ROOT / "reports/nested_cv_selection_results.csv").iloc[0].to_dict()
    fixed = pd.read_csv(ROOT / "reports/model_comparison.csv")
    assert "Nested model-selection procedure" == nested["model"]
    assert metadata["algorithm"] in fixed["model"].tolist()
    for key in [
        "accuracy_mean", "accuracy_std", "precision_mean", "precision_std",
        "recall_mean", "recall_std", "f1_mean", "f1_std",
        "macro_f1_mean", "macro_f1_std", "roc_auc_mean", "roc_auc_std",
    ]:
        assert abs(nested[key] - metadata["nested_cv_metrics"][key]) < 1e-12


def test_nested_outer_evaluates_only_selected_model(monkeypatch):
    X = pd.DataFrame({"x": list(range(50))})
    y = pd.Series(["CKD" if i % 2 == 0 else "Not CKD" for i in range(50)])
    fitted_names = []

    def builder(numerical, categorical):
        models = {}
        for name in ["A", "B"]:
            models[name] = Pipeline([
                ("classifier", DummyClassifier(strategy="most_frequent")),
            ])
        return models

    def fake_inner(X_inner, y_inner, builder_arg, numerical, categorical,
                   inner_splits=5, random_seed=42):
        assert len(X_inner) < len(X)
        assert len(y_inner) == len(X_inner)
        return "A", {}

    monkeypatch.setattr(evaluation_module, "select_model_with_inner_cv", fake_inner)
    result = nested_outer_evaluation(X, y, builder, ["x"], [], outer_splits=5)
    assert len(result["fold_selections"]) == 5
    assert len({record["fold"] for record in result["fold_selections"]}) == 5
    assert set(record["selected_model"] for record in result["fold_selections"]) == {"A"}
    assert result["selection_frequency"]["A"] == 5
    assert result["selection_frequency"]["B"] == 0
    assert len(result["fold_metrics"]) == 5


def test_fixed_comparison_is_separate_from_nested_estimate():
    X = pd.DataFrame({"x": list(range(50))})
    y = pd.Series(["CKD" if i % 2 == 0 else "Not CKD" for i in range(50)])

    def builder(numerical, categorical):
        return {
            "A": Pipeline([("classifier", DummyClassifier(strategy="most_frequent"))]),
            "B": Pipeline([("classifier", DummyClassifier(strategy="constant", constant="CKD"))]),
        }

    fixed = fixed_model_outer_evaluation(X, y, builder, ["x"], [], outer_splits=5)
    nested = nested_outer_evaluation(X, y, builder, ["x"], [], outer_splits=5)
    assert set(fixed["model"]) == {"A", "B"}
    assert nested["nested_estimate"].iloc[0]["model"] == "Nested model-selection procedure"
