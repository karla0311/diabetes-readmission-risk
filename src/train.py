# Imports
from pathlib import Path
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from preprocessing import (
    build_preprocessor,
    identify_feature_types,
    separate_features_target,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent

SPLIT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "splits"
)

# Load training and validation data
def load_data():

    train = pd.read_csv(
        SPLIT_DIR / "train.csv",
        low_memory=False,
    )

    validation = pd.read_csv(
        SPLIT_DIR / "validation.csv",
        low_memory=False,
    )

    print("--- Loaded data ---")
    print(f"Training encounters: {len(train):,}")
    print(f"Validation encounters: {len(validation):,}")

    return train, validation

# Model evaluation
def evaluate_model(name, model, X, y):

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)[:, 1]

    accuracy = accuracy_score(
        y,
        predictions,
    )

    precision = precision_score(
        y,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y,
        predictions,
        zero_division=0,
    )

    pr_auc = average_precision_score(
        y,
        probabilities,
    )

    roc_auc = roc_auc_score(
        y,
        probabilities,
    )

    matrix = confusion_matrix(
        y,
        predictions,
    )

    print(f"\n--- {name} ---")

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"PR-AUC/AP: {pr_auc:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    print("\nConfusion matrix:")
    print(matrix)

    return {
        "model": name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
    }

# Majority-class baseline
def train_dummy_model(X_train, y_train):

    model = DummyClassifier(
        strategy="most_frequent"
    )

    model.fit(
        X_train,
        y_train,
    )

    return model


# Logistic regression pipeline
def build_logistic_model(
    categorical_columns,
    numerical_columns,
):

    preprocessor = build_preprocessor(
        categorical_columns,
        numerical_columns,
    )

    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    return model

# Train and evaluate baseline models
def main():

    train, validation = load_data()

    X_train, y_train = separate_features_target(
        train
    )

    X_validation, y_validation = (
        separate_features_target(validation)
    )

    categorical_columns, numerical_columns = (
        identify_feature_types(X_train)
    )

    results = []

    # Majority-class baseline

    print("\nTraining majority-class baseline...")

    dummy_model = train_dummy_model(
        X_train,
        y_train,
    )

    dummy_results = evaluate_model(
        "Majority-class baseline",
        dummy_model,
        X_validation,
        y_validation,
    )

    results.append(dummy_results)

    # Logistic regression

    print("\nTraining logistic regression...")

    logistic_model = build_logistic_model(
        categorical_columns,
        numerical_columns,
    )

    logistic_model.fit(
        X_train,
        y_train,
    )

    logistic_results = evaluate_model(
        "Logistic regression",
        logistic_model,
        X_validation,
        y_validation,
    )

    results.append(logistic_results)

    # Comparison

    results_df = pd.DataFrame(results)

    print("\n--- Model comparison ---")

    print(
        results_df
        .set_index("model")
        .round(4)
    )


if __name__ == "__main__":
    main()

