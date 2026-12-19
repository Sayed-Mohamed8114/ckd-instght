
from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from datetime import datetime, timezone
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from src.data_loader import load_ckd_arff
from src.data_cleaning import clean_ckd_dataset
from src.preprocessing import split_feature_types, create_preprocessor
from src.model_training import build_models
from src.evaluation import (
    calculate_metrics,
    nested_outer_evaluation,
    fixed_model_outer_evaluation,
    select_model_with_inner_cv,
)
from src.prediction import predict_individual


PROJECT_ROOT = Path(__file__).resolve().parent

ARFF_PATH = (
    PROJECT_ROOT
    / "data/raw/chronic_kidney_disease/Chronic_Kidney_Disease/"
    / "chronic_kidney_disease_full.arff"
)

RANDOM_SEED = 42


def create_project_directories():
    directories = [
        PROJECT_ROOT / "data/processed",
        PROJECT_ROOT / "reports",
        PROJECT_ROOT / "reports/figures",
        PROJECT_ROOT / "models",
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def build_models_for_features(feature_numerical, feature_categorical):
    preprocessor = create_preprocessor(
        feature_numerical,
        feature_categorical,
    )
    return build_models(preprocessor)


def save_json(data, path):
    path.write_text(
        json.dumps(data, indent=2, default=str),
        encoding="utf-8",
    )


def save_nested_reports(nested_result):
    nested_result["nested_estimate"].to_csv(
        PROJECT_ROOT / "reports/nested_cv_selection_results.csv",
        index=False,
    )

    fold_records = [
        {
            "fold": record["fold"],
            "selected_model": record["selected_model"],
        }
        for record in nested_result["fold_selections"]
    ]

    pd.DataFrame(fold_records).to_csv(
        PROJECT_ROOT / "reports/nested_cv_fold_selections.csv",
        index=False,
    )

    save_json(
        nested_result["fold_metrics"],
        PROJECT_ROOT / "reports/nested_cv_fold_metrics.json",
    )

    save_json(
        nested_result["selection_frequency"],
        PROJECT_ROOT / "reports/nested_cv_selection_frequency.json",
    )

    return fold_records


def save_historical_holdout(X, y, numerical, categorical):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    historical_results = []

    for name, model in build_models_for_features(
        numerical,
        categorical,
    ).items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        probabilities = (
            model.predict_proba(X_test)
            if hasattr(model, "predict_proba")
            else None
        )

        metrics = calculate_metrics(
            y_test,
            predictions,
            probabilities,
            model.classes_,
        )

        historical_results.append({
            "model": name,
            **metrics,
        })

    historical_comparison = pd.DataFrame(historical_results)

    historical_comparison.to_csv(
        PROJECT_ROOT / "reports/historical_holdout_results.csv",
        index=False,
    )

    return historical_comparison


def save_model_comparison_plot(fixed_comparison):
    figures = PROJECT_ROOT / "reports/figures"

    comparison_plot = fixed_comparison.sort_values(
        "recall_mean",
        ascending=True,
    )

    plt.figure(figsize=(10, 6))

    plt.barh(
        comparison_plot["model"],
        comparison_plot["recall_mean"],
        color="#2a9d8f",
    )

    plt.xlabel("Mean CKD Recall")
    plt.ylabel("Model")
    plt.title("Fixed Models: Outer Cross-Validation Recall")
    plt.xlim(0, 1.05)

    plt.tight_layout()

    plt.savefig(
        figures / "model_recall_comparison.png",
        dpi=150,
    )

    plt.close()


def save_nested_metrics_plot(nested_comparison):
    figures = PROJECT_ROOT / "reports/figures"

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "macro_f1",
        "roc_auc",
    ]

    values = [
        nested_comparison.iloc[0][f"{metric}_mean"]
        for metric in metrics
    ]

    plt.figure(figsize=(9, 5))

    plt.bar(
        metrics,
        values,
        color="#457b9d",
    )

    plt.ylabel("Mean Score")
    plt.title("Nested Cross-Validation Performance")
    plt.ylim(0, 1.05)

    plt.tight_layout()

    plt.savefig(
        figures / "nested_cv_metrics.png",
        dpi=150,
    )

    plt.close()


def save_metadata(
    cleaned,
    X,
    numerical,
    categorical,
    selected_name,
    nested_comparison,
    nested_result,
    inner_full_results,
    fold_records,
    historical_comparison,
):
    nested_metrics = nested_comparison.iloc[0].to_dict()

    metadata = {
        "project": (
            "Chronic Kidney Disease Prediction "
            "and Interactive Data Analysis"
        ),
        "algorithm": selected_name,
        "best_model": selected_name,
        "target": "class",
        "target_classes": ["CKD", "Not CKD"],
        "feature_columns": X.columns.tolist(),
        "numerical_features": numerical,
        "categorical_features": categorical,
        "training_dataset": "data/processed/cleaned_ckd.csv",
        "dataset_rows": int(cleaned.shape[0]),
        "dataset_columns": int(cleaned.shape[1]),
        "dataset_features": int(X.shape[1]),
        "final_training_rows": int(cleaned.shape[0]),
        "random_seed": RANDOM_SEED,
        "missing_value_strategy": {
            "numerical": "median",
            "categorical": "most_frequent",
        },
        "evaluation": {
            "method": "nested_stratified_cross_validation",
            "outer_folds": 5,
            "inner_folds": 5,
            "outer_shuffle": True,
            "inner_shuffle": True,
            "selection_metric_primary": "CKD recall",
            "selection_metric_secondary": "macro F1",
            "selection_tie_breaker": "accuracy",
            "outer_evaluation_is_model_comparison": False,
            "fixed_algorithm_outer_comparison": True,
            "final_algorithm_selection": (
                "5-fold inner CV on complete available dataset"
            ),
        },
        "nested_cv_metrics": nested_metrics,
        "nested_cv_fold_selections": fold_records,
        "nested_cv_selection_frequency": (
            nested_result["selection_frequency"]
        ),
        "fixed_model_comparison_report": (
            "reports/model_comparison.csv"
        ),
        "nested_cv_selection_report": (
            "reports/nested_cv_selection_results.csv"
        ),
        "full_dataset_inner_cv_metrics": (
            inner_full_results[selected_name]
        ),
        "historical_holdout": {
            "status": (
                "Historical comparison only; "
                "not an unbiased final performance estimate"
            ),
            "split": "80/20 stratified, seed 42",
            "train_rows": 317,
            "test_rows": 80,
            "used_for_final_model_selection": False,
        },
        "historical_holdout_report": (
            "reports/historical_holdout_results.csv"
        ),
        "training_date": datetime.now(timezone.utc).isoformat(),
        "disclaimer": (
            "Educational use only. "
            "This is not a medical diagnosis."
        ),
    }

    save_json(
        metadata,
        PROJECT_ROOT / "models/model_metadata.json",
    )


def main():
    create_project_directories()
    sns.set_theme(style="whitegrid")

    print("Loading raw dataset...")

    raw = load_ckd_arff(ARFF_PATH)

    print("Cleaning dataset...")

    cleaned = clean_ckd_dataset(raw)

    cleaned.to_csv(
        PROJECT_ROOT / "data/processed/cleaned_ckd.csv",
        index=False,
    )

    X = cleaned.drop(columns=["class"])
    y = cleaned["class"]

    numerical, categorical = split_feature_types(
        cleaned,
        "class",
    )

    print(f"Dataset shape: {cleaned.shape}")
    print(f"Numerical features: {len(numerical)}")
    print(f"Categorical features: {len(categorical)}")

    print("\nRunning Nested Cross-Validation...")

    nested_result = nested_outer_evaluation(
        X,
        y,
        build_models_for_features,
        numerical,
        categorical,
        outer_splits=5,
        random_seed=RANDOM_SEED,
    )

    nested_comparison = nested_result["nested_estimate"]

    print("\nRunning Fixed Model Comparison...")

    fixed_comparison = fixed_model_outer_evaluation(
        X,
        y,
        build_models_for_features,
        numerical,
        categorical,
        outer_splits=5,
        random_seed=RANDOM_SEED,
    )

    fixed_comparison.to_csv(
        PROJECT_ROOT / "reports/model_comparison.csv",
        index=False,
    )

    fold_records = save_nested_reports(nested_result)

    print("\nSelecting final model using full-dataset Inner CV...")

    selected_name, inner_full_results = select_model_with_inner_cv(
        X,
        y,
        build_models_for_features,
        numerical,
        categorical,
        inner_splits=5,
        random_seed=RANDOM_SEED,
    )

    print(f"Selected model: {selected_name}")

    print("\nTraining final model on the complete dataset...")

    final_model = build_models_for_features(
        numerical,
        categorical,
    )[selected_name]

    final_model.fit(X, y)

    joblib.dump(
        final_model,
        PROJECT_ROOT / "models/best_ckd_model.joblib",
    )

    print("\nSaving historical holdout comparison...")

    historical_comparison = save_historical_holdout(
        X,
        y,
        numerical,
        categorical,
    )

    save_model_comparison_plot(fixed_comparison)
    save_nested_metrics_plot(nested_comparison)

    save_metadata(
        cleaned,
        X,
        numerical,
        categorical,
        selected_name,
        nested_comparison,
        nested_result,
        inner_full_results,
        fold_records,
        historical_comparison,
    )

    sample = X.iloc[[0]].to_dict(
        orient="records"
    )[0]

    prediction, probabilities = predict_individual(
        final_model,
        sample,
    )

    print("\nTraining completed successfully.")

    print(json.dumps({
        "dataset_rows": int(cleaned.shape[0]),
        "dataset_columns": int(cleaned.shape[1]),
        "missing_values_after_cleaning": int(
            cleaned.isna().sum().sum()
        ),
        "selected_model": selected_name,
        "final_training_rows": int(X.shape[0]),
        "nested_cv_comparison": (
            nested_comparison.to_dict(orient="records")
        ),
        "fixed_model_comparison": (
            fixed_comparison.to_dict(orient="records")
        ),
        "sample_prediction": prediction,
        "sample_probabilities": probabilities,
        "saved_model": "models/best_ckd_model.joblib",
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
