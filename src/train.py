# Imports
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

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
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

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

OUTPUT_DIR = (
    PROJECT_DIR
    / "outputs"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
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

# Capacity-based evaluation
def evaluate_capacity(name, model, X, y):
    """
    Evaluate how many actual 30-day readmissions are captured
    when follow-up is limited to the highest-risk encounters.
    """

    probabilities = model.predict_proba(X)[:, 1]

    ranking = pd.DataFrame({
        "actual": y.to_numpy(),
        "risk": probabilities,
    })

    # Highest predicted risk first.
    ranking = ranking.sort_values(
        "risk",
        ascending=False,
    ).reset_index(drop=True)

    total_readmissions = ranking["actual"].sum()

    print(f"\n--- {name}: Capacity analysis ---")
    print(
        f"Total observed 30-day readmissions: "
        f"{total_readmissions:,}"
    )

    results = {}

    for capacity in [0.10, 0.20]:

        number_selected = int(
            len(ranking) * capacity
        )

        selected = ranking.iloc[
            :number_selected
        ]

        captured = selected["actual"].sum()

        capture_rate = (
            captured / total_readmissions
        )

        lift = (
            capture_rate / capacity
        )

        precision_at_capacity = (
            captured / number_selected
        )

        label = int(capacity * 100)

        print(f"\nTop {label}%:")
        print(
            f"Encounters selected: "
            f"{number_selected:,}"
        )
        print(
            f"Readmissions captured: "
            f"{captured:,}"
        )
        print(
            f"Capture rate: "
            f"{capture_rate:.2%}"
        )
        print(
            f"Precision: "
            f"{precision_at_capacity:.2%}"
        )
        print(
            f"Lift over random: "
            f"{lift:.2f}x"
        )

        results[f"capture_{label}"] = (
            capture_rate
        )

        results[f"lift_{label}"] = lift

    return results

# ============================================================
# Probability calibration evaluation
# ============================================================

def evaluate_calibration(name, model, X, y):
    """
    Evaluate whether predicted probabilities correspond
    reasonably well to observed 30-day readmission rates.
    """

    probabilities = model.predict_proba(X)[:, 1]

    brier = brier_score_loss(
        y,
        probabilities,
    )

    fraction_positive, mean_predicted = (
        calibration_curve(
            y,
            probabilities,
            n_bins=10,
            strategy="quantile",
        )
    )

    print(f"\n--- {name}: Calibration ---")
    print(f"Brier score: {brier:.4f}")

    return {
        "name": name,
        "brier": brier,
        "mean_predicted": mean_predicted,
        "fraction_positive": fraction_positive,
    }

# ============================================================
# Calibration plot
# ============================================================

def plot_calibration(calibration_results):

    plt.figure(figsize=(8, 6))

    # Perfect calibration reference.
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    for result in calibration_results:

        plt.plot(
            result["mean_predicted"],
            result["fraction_positive"],
            marker="o",
            label=result["name"],
        )

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed readmission rate")
    plt.title("Validation Set Calibration")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plot_path = (
        OUTPUT_DIR
        / "validation_calibration.png"
    )

    plt.savefig(
        plot_path,
        dpi=300,
    )

    plt.close()

    print(
        "\nCalibration plot saved to:",
        plot_path,
    )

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
                    n_estimators=300,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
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

    # Random forest

    print("\nTraining random forest...")

    random_forest_model = build_random_forest_model(
        categorical_columns,
        numerical_columns,
    )

    random_forest_model.fit(
        X_train,
        y_train,
    )

    random_forest_results = evaluate_model(
        "Random forest",
        random_forest_model,
        X_validation,
        y_validation,
    )

    results.append(random_forest_results)

    # XGBoost

    print("\nTraining XGBoost...")

    xgboost_model = build_xgboost_model(
        categorical_columns,
        numerical_columns,
        y_train,
    )

    xgboost_model.fit(
        X_train,
        y_train,
    )

    xgboost_results = evaluate_model(
        "XGBoost",
        xgboost_model,
        X_validation,
        y_validation,
    )

    results.append(xgboost_results)

    # Capacity-based ranking evaluation

    print("\n========================================")
    print("CAPACITY-BASED EVALUATION")
    print("========================================")

    logistic_capacity = evaluate_capacity(
        "Logistic regression",
        logistic_model,
        X_validation,
        y_validation,
    )

    random_forest_capacity = evaluate_capacity(
        "Random forest",
        random_forest_model,
        X_validation,
        y_validation,
    )

    xgboost_capacity = evaluate_capacity(
        "XGBoost",
        xgboost_model,
        X_validation,
        y_validation,
    )

    # Probability calibration
    print("\n========================================")
    print("PROBABILITY CALIBRATION")
    print("========================================")

    logistic_calibration = evaluate_calibration(
        "Logistic regression",
        logistic_model,
        X_validation,
        y_validation,
    )

    random_forest_calibration = evaluate_calibration(
        "Random forest",
        random_forest_model,
        X_validation,
        y_validation,
    )

    xgboost_calibration = evaluate_calibration(
        "XGBoost",
        xgboost_model,
        X_validation,
        y_validation,
    )

    plot_calibration([
        logistic_calibration,
        random_forest_calibration,
        xgboost_calibration,
    ])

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
