"""
Model building with experiment tracking.

Compares three tree ensembles - Random Forest, Gradient Boosting and XGBoost -
tuning each with cross-validated grid search, logging every parameter set and
metric to MLflow, then saving the winning pipeline for deployment.

The saved artifact is a complete sklearn Pipeline (preprocessing + classifier),
so the Streamlit app never needs to know which algorithm won.

Run from the repository root:  python src/train.py
"""

import json
import os

import joblib
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
MODEL_DIR = os.path.join(ROOT, "model")

RANDOM_STATE = 42
CV_FOLDS = 5

CATEGORICAL_FEATURES = [
    "TypeofContact",
    "Occupation",
    "Gender",
    "MaritalStatus",
    "Designation",
]


def load_splits():
    X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).squeeze("columns")
    y_test = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).squeeze("columns")
    return X_train, X_test, y_train, y_test


def build_preprocessor() -> ColumnTransformer:
    """One-hot the categorical columns, pass the numeric ones straight through."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            )
        ],
        remainder="passthrough",
    )


def candidate_models(positive_weight: float) -> dict:
    """Return {name: (estimator, param_grid)} for the three candidates.

    Grids are deliberately small so the GitHub Actions run finishes quickly.
    Widen them locally if you want a more thorough search.
    """
    return {
        "RandomForest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "classifier__n_estimators": [200, 400],
                "classifier__max_depth": [None, 12],
                "classifier__min_samples_leaf": [1, 3],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "classifier__n_estimators": [200, 400],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [3, 5],
                "classifier__subsample": [0.8, 1.0],
            },
        ),
        "XGBoost": (
            XGBClassifier(
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                n_jobs=-1,
            ),
            {
                "classifier__n_estimators": [200, 400],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [3, 6],
                # Counteracts the class imbalance: 1.0 leaves it alone,
                # positive_weight reweights positives to match negatives.
                "classifier__scale_pos_weight": [1.0, positive_weight],
            },
        ),
    }


def evaluate(model, X_test, y_test) -> dict:
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }


def main() -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test = load_splits()
    print(f"Train: {X_train.shape}  Test: {X_test.shape}")
    print(f"Positive rate - train {y_train.mean():.1%}, test {y_test.mean():.1%}\n")

    # Only about 19% of customers buy, so accuracy is a misleading headline:
    # predicting "nobody buys" would score 81%. Models are selected on F1,
    # which balances catching real buyers against wasting sales calls.
    positive_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    # SQLite rather than the ./mlruns file store: recent MLflow versions have
    # put the filesystem backend into maintenance mode, and a single .db file
    # is easier to publish as a workflow artifact.
    mlflow.set_tracking_uri(f"sqlite:///{os.path.join(ROOT, 'mlflow.db')}")
    mlflow.set_experiment("wellness-tourism-package")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = []
    best = {"name": None, "cv_f1": -1.0, "model": None, "params": None, "metrics": None}

    with mlflow.start_run(run_name="model-comparison"):
        mlflow.log_param("cv_folds", CV_FOLDS)
        mlflow.log_param("train_rows", len(X_train))
        mlflow.log_param("test_rows", len(X_test))
        mlflow.log_param("selection_metric", "f1")

        for name, (estimator, grid) in candidate_models(positive_weight).items():
            print(f"--- Tuning {name} ---")

            pipeline = Pipeline(
                [("preprocessor", build_preprocessor()), ("classifier", estimator)]
            )
            search = GridSearchCV(
                pipeline,
                param_grid=grid,
                scoring="f1",
                cv=cv,
                n_jobs=-1,
                verbose=0,
            )
            search.fit(X_train, y_train)

            metrics = evaluate(search.best_estimator_, X_test, y_test)
            cv_f1 = float(search.best_score_)

            print(f"Best CV F1: {cv_f1:.4f}")
            print(f"Best params: {search.best_params_}")
            print(
                "Test - "
                + "  ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
                + "\n"
            )

            # A nested run per candidate keeps every tuned parameter set and
            # its scores in MLflow, not just the winner's.
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_param("algorithm", name)
                mlflow.log_params(
                    {k.replace("classifier__", ""): v for k, v in search.best_params_.items()}
                )
                mlflow.log_metric("cv_f1", cv_f1)
                for metric_name, value in metrics.items():
                    mlflow.log_metric(f"test_{metric_name}", value)

                # Every combination the search tried, not only the best one.
                for index, candidate_params in enumerate(search.cv_results_["params"]):
                    mlflow.log_metric(
                        "grid_mean_cv_f1",
                        float(search.cv_results_["mean_test_score"][index]),
                        step=index,
                    )

            results.append({"model": name, "cv_f1": cv_f1, **metrics})

            if cv_f1 > best["cv_f1"]:
                best = {
                    "name": name,
                    "cv_f1": cv_f1,
                    "model": search.best_estimator_,
                    "params": search.best_params_,
                    "metrics": metrics,
                }

        # The winner is chosen on cross-validated F1 rather than test F1, so the
        # test set stays an honest estimate of performance rather than something
        # the selection was fitted to.
        print(f"=== Winner: {best['name']} (CV F1 {best['cv_f1']:.4f}) ===")
        mlflow.log_param("best_model", best["name"])
        mlflow.log_metric("best_cv_f1", best["cv_f1"])
        for metric_name, value in best["metrics"].items():
            mlflow.log_metric(f"best_test_{metric_name}", value)

        predictions = best["model"].predict(X_test)
        print("\nClassification report")
        print(classification_report(y_test, predictions, digits=4))
        print("Confusion matrix")
        print(confusion_matrix(y_test, predictions))

    comparison = pd.DataFrame(results).sort_values("cv_f1", ascending=False)
    comparison.to_csv(os.path.join(MODEL_DIR, "model_comparison.csv"), index=False)
    print("\nModel comparison")
    print(comparison.round(4).to_string(index=False))

    model_path = os.path.join(MODEL_DIR, "best_model.joblib")
    joblib.dump(best["model"], model_path)

    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as handle:
        json.dump(
            {
                "best_model": best["name"],
                "cv_f1": best["cv_f1"],
                "best_params": {
                    k.replace("classifier__", ""): v for k, v in best["params"].items()
                },
                "test_metrics": best["metrics"],
                "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
            },
            handle,
            indent=2,
            default=str,
        )

    print(f"\nSaved {model_path}")


if __name__ == "__main__":
    main()
