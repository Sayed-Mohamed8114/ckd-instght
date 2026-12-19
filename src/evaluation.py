import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)
from sklearn.metrics import make_scorer
from sklearn.model_selection import cross_validate, StratifiedKFold



CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def evaluate_model(model, X_train, y_train, X_test, y_test):
    cv = cross_validate(
        model, X_train, y_train, cv=CV,
        scoring={
            "accuracy": "accuracy",
            "precision": make_scorer(precision_score, pos_label="CKD", zero_division=0),
            "recall": make_scorer(recall_score, pos_label="CKD", zero_division=0),
            "f1": make_scorer(f1_score, pos_label="CKD", zero_division=0),
        },
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    result = {
        "cv_accuracy": cv["test_accuracy"].mean(),
        "cv_precision": cv["test_precision"].mean(),
        "cv_recall": cv["test_recall"].mean(),
        "cv_f1": cv["test_f1"].mean(),
        "test_accuracy": accuracy_score(y_test, predictions),
        "test_precision": precision_score(y_test, predictions, pos_label="CKD", zero_division=0),
        "test_recall": recall_score(y_test, predictions, pos_label="CKD", zero_division=0),
        "test_f1": f1_score(y_test, predictions, pos_label="CKD", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=["CKD", "Not CKD"]),
        "classification_report": classification_report(y_test, predictions, zero_division=0),
    }
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_test)
        positive_index = list(model.classes_).index("CKD")
        result["test_roc_auc"] = roc_auc_score((y_test == "CKD").astype(int), probabilities[:, positive_index])
    else:
        result["test_roc_auc"] = None
    return result


def build_comparison_table(results: dict) -> pd.DataFrame:
    rows = []
    for name, result in results.items():
        rows.append({
            "model": name,
            "cv_accuracy": result["cv_accuracy"],
            "cv_precision": result["cv_precision"],
            "cv_recall": result["cv_recall"],
            "cv_f1": result["cv_f1"],
            "test_accuracy": result["test_accuracy"],
            "test_precision": result["test_precision"],
            "test_recall": result["test_recall"],
            "test_f1": result["test_f1"],
            "test_roc_auc": result.get("test_roc_auc"),
        })
    return pd.DataFrame(rows).sort_values("test_recall", ascending=False)


def calculate_metrics(y_true, y_pred, y_prob=None, classes=None) -> dict:
    result = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label="CKD", zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label="CKD", zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label="CKD", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    if y_prob is not None and classes is not None and "CKD" in classes:
        result["roc_auc"] = roc_auc_score(
            (pd.Series(y_true).to_numpy() == "CKD").astype(int),
            y_prob[:, list(classes).index("CKD")],
        )
    else:
        result["roc_auc"] = None
    return result


def rank_inner_cv_results(results: dict) -> str:
    selected_name = None
    selected_key = None
    for name, metrics in results.items():
        key = (
            metrics["recall_mean"],
            metrics["macro_f1_mean"],
            metrics["accuracy_mean"],
        )
        if selected_key is None or key > selected_key:
            selected_name = name
            selected_key = key
    return selected_name


def select_model_with_inner_cv(X, y, build_models_callable, numerical, categorical,
                               inner_splits=5, random_seed=42) -> tuple:
    inner_cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=random_seed)
    scoring = {
        "accuracy": "accuracy",
        "precision_ckd": make_scorer(precision_score, pos_label="CKD", zero_division=0),
        "recall_ckd": make_scorer(recall_score, pos_label="CKD", zero_division=0),
        "f1_ckd": make_scorer(f1_score, pos_label="CKD", zero_division=0),
        "macro_f1": make_scorer(f1_score, average="macro", zero_division=0),
    }
    results = {}
    for name, model in build_models_callable(numerical, categorical).items():
        cv = cross_validate(model, X, y, cv=inner_cv, scoring=scoring, n_jobs=-1)
        results[name] = {
            "accuracy_mean": float(cv["test_accuracy"].mean()),
            "accuracy_std": float(cv["test_accuracy"].std()),
            "precision_mean": float(cv["test_precision_ckd"].mean()),
            "precision_std": float(cv["test_precision_ckd"].std()),
            "recall_mean": float(cv["test_recall_ckd"].mean()),
            "recall_std": float(cv["test_recall_ckd"].std()),
            "f1_mean": float(cv["test_f1_ckd"].mean()),
            "f1_std": float(cv["test_f1_ckd"].std()),
            "macro_f1_mean": float(cv["test_macro_f1"].mean()),
            "macro_f1_std": float(cv["test_macro_f1"].std()),
        }
    return rank_inner_cv_results(results), results


def nested_outer_evaluation(X, y, build_models_callable, numerical, categorical,
                            outer_splits=5, random_seed=42) -> tuple:
    """Evaluate the complete inner-CV selection procedure."""
    outer_cv = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=random_seed)
    fold_selected = []
    selected_fold_metrics = []

    for fold, (train_index, test_index) in enumerate(outer_cv.split(X, y), start=1):
        X_train = X.iloc[train_index]
        y_train = y.iloc[train_index]
        X_test = X.iloc[test_index]
        y_test = y.iloc[test_index]

        selected_name, inner_results = select_model_with_inner_cv(
            X_train, y_train, build_models_callable, numerical, categorical,
            inner_splits=5, random_seed=random_seed,
        )
        fold_selected.append({
            "fold": fold,
            "selected_model": selected_name,
            "inner_results": inner_results,
        })

        selected_model = build_models_callable(numerical, categorical)[selected_name]
        selected_model.fit(X_train, y_train)
        prediction = selected_model.predict(X_test)
        probability = (
            selected_model.predict_proba(X_test)
            if hasattr(selected_model, "predict_proba")
            else None
        )
        fold_metrics = calculate_metrics(
            y_test, prediction, probability, selected_model.classes_
        )
        fold_metrics["selected_model"] = selected_name
        fold_metrics["predictions"] = prediction.tolist()
        selected_fold_metrics.append(fold_metrics)

    aggregate = {"model": "Nested model-selection procedure"}
    for metric in ["accuracy", "precision", "recall", "f1", "macro_f1", "roc_auc"]:
        values = [
            metrics[metric]
            for metrics in selected_fold_metrics
            if metrics[metric] is not None
        ]
        aggregate[f"{metric}_mean"] = float(pd.Series(values).mean()) if values else None
        aggregate[f"{metric}_std"] = (
            float(pd.Series(values).std(ddof=1)) if len(values) > 1 else 0.0
        )

    frequency = {
        name: 0
        for name in build_models_callable(numerical, categorical).keys()
    }
    for record in fold_selected:
        frequency[record["selected_model"]] += 1

    result = {
        "nested_estimate": pd.DataFrame([aggregate]),
        "fold_selections": fold_selected,
        "fold_metrics": selected_fold_metrics,
        "selection_frequency": frequency,
    }
    return result


def fixed_model_outer_evaluation(X, y, build_models_callable, numerical, categorical,
                                 outer_splits=5, random_seed=42) -> pd.DataFrame:
    """Evaluate every fixed algorithm on the same outer test folds."""
    outer_cv = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=random_seed)
    fold_metrics = {name: [] for name in build_models_callable(numerical, categorical)}

    for train_index, test_index in outer_cv.split(X, y):
        X_train = X.iloc[train_index]
        y_train = y.iloc[train_index]
        X_test = X.iloc[test_index]
        y_test = y.iloc[test_index]
        for name, model in build_models_callable(numerical, categorical).items():
            model.fit(X_train, y_train)
            prediction = model.predict(X_test)
            probability = (
                model.predict_proba(X_test)
                if hasattr(model, "predict_proba")
                else None
            )
            fold_metrics[name].append(
                calculate_metrics(y_test, prediction, probability, model.classes_)
            )

    comparison = []
    for name, metrics_by_fold in fold_metrics.items():
        row = {"model": name}
        for metric in ["accuracy", "precision", "recall", "f1", "macro_f1", "roc_auc"]:
            values = [metrics[metric] for metrics in metrics_by_fold if metrics[metric] is not None]
            row[f"{metric}_mean"] = float(pd.Series(values).mean()) if values else None
            row[f"{metric}_std"] = float(pd.Series(values).std(ddof=1)) if len(values) > 1 else 0.0
        comparison.append(row)
    return pd.DataFrame(comparison)
