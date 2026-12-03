# Imports
from pathlib import Path
import joblib
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from evaluation import (
    calibration_metrics,
    capacity_metrics,
    classification_metrics,
    plot_calibration,
)
from preprocessing import (
    build_preprocessor,
    engineer_features,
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

OUTPUT_DIR = (
    PROJECT_DIR
    / "outputs"
)

MODEL_DIR = (
    PROJECT_DIR
    / "models"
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
                    C=0.04335281794951567,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    return model

# Random forest pipeline
def build_random_forest_model(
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
                RandomForestClassifier(
                    min_samples_leaf=20,
                    max_features=0.5,
                    max_depth=15,
                    n_estimators=300,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return model

# Gradient-boosted tree pipeline (XGBoost)
def build_xgboost_model(
    categorical_columns,
    numerical_columns,
    y_train,
):

    preprocessor = build_preprocessor(
        categorical_columns,
        numerical_columns,
    )

    # Give additional weight to the minority positive class.
    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()

    scale_pos_weight = (
        negative_count / positive_count
    )

    print(
        f"\nXGBoost scale_pos_weight: "
        f"{scale_pos_weight:.2f}"
    )

    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "classifier",
                XGBClassifier(
                    min_child_weight=15,
                    n_estimators=554,
                    subsample=0.8439986631130484,
                    max_depth=5,
                    learning_rate=0.021930986997479973,
                    colsample_bytree=0.6063865008880857,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return model

# Save a fitted model
def save_model(model, name):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # "Random forest" -> "random_forest.joblib"
    slug = name.lower().replace(" ", "_").replace("-", "_")

    path = MODEL_DIR / f"{slug}.joblib"

    joblib.dump(model, path)

    print(f"Saved model to: {path}")

    return path

# Train, evaluate, and save all models
def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train, validation = load_data()

    X_train, y_train = separate_features_target(train)
    X_validation, y_validation = (
        separate_features_target(validation)
    )

    X_train = engineer_features(X_train)
    X_validation = engineer_features(X_validation)
    
    categorical_columns, numerical_columns = (
        identify_feature_types(X_train)
    )

    # Unfitted models, in training order.
    models = {
        "Majority-class baseline": DummyClassifier(
            strategy="most_frequent"
        ),
        "Logistic regression": build_logistic_model(
            categorical_columns,
            numerical_columns,
        ),
        "Random forest": build_random_forest_model(
            categorical_columns,
            numerical_columns,
        ),
        "XGBoost": build_xgboost_model(
            categorical_columns,
            numerical_columns,
            y_train,
        ),
    }

    # The baseline predicts the same value for everyone,
    # so ranking and calibration are not meaningful for it.
    BASELINE = "Majority-class baseline"

    results = []
    calibration_results = []

    for name, model in models.items():

        print("\n========================================")
        print(f"{name.upper()}")
        print("========================================")

        print(f"\nTraining {name}...")

        model.fit(
            X_train,
            y_train,
        )

        save_model(model, name)

        # Predict once and reuse for every metric.
        y_prob = model.predict_proba(X_validation)[:, 1]

        row = classification_metrics(
            name,
            y_validation,
            y_prob,
        )

        if name != BASELINE:

            row.update(
                capacity_metrics(
                    name,
                    y_validation,
                    y_prob,
                )
            )

            calibration = calibration_metrics(
                name,
                y_validation,
                y_prob,
            )

            row["brier"] = calibration["brier"]

            calibration_results.append(calibration)

        results.append(row)

    plot_calibration(
        calibration_results,
        OUTPUT_DIR / "validation_calibration.png",
        title="Validation Set Calibration",
    )

    # Comparison
    results_df = pd.DataFrame(results).set_index("model")

    metrics_path = OUTPUT_DIR / "validation_metrics.csv"

    results_df.to_csv(metrics_path)

    print("\n--- Model comparison ---")
    print(results_df.round(4).to_string())

    print(f"\nSaved metrics to: {metrics_path}")


if __name__ == "__main__":
    main()
