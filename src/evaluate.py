# This evaluates the calibrated XGBoost model selected using the validation set (does NOT retrain or tune the model)
# The decision threshold and risk-tier cutoffs are the ones chosen on validation by risk_tiers.py

# Imports
from pathlib import Path

import joblib
import pandas as pd

from preprocessing import (
    engineer_features,
    separate_features_target,
)

from evaluation import (
    classification_metrics,
    capacity_metrics,
    calibration_metrics,
    plot_calibration,
)

from risk_tiers import (
    assign_tiers,
    load_cutoffs,
    summarize_tiers,
)

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

SPLIT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "splits"
)

MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "xgboost_calibrated.joblib"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "outputs"
)

TEST_DATA_PATH = (
    SPLIT_DIR
    / "test.csv"
)

# Load the untouched test set
def load_test_data():
    """
    Load the held-out test set.

    The test set was not used for model training or model
    selection.
    """

    test = pd.read_csv(
        TEST_DATA_PATH,
        low_memory=False,
    )

    print("========================================")
    print("FINAL TEST-SET EVALUATION")
    print("========================================")

    print(f"\nTest encounters: {len(test):,}")
    print(
        f"Unique test patients: "
        f"{test['patient_nbr'].nunique():,}"
    )

    print(
        f"Observed 30-day readmissions: "
        f"{test['readmitted_30d'].sum():,}"
    )

    print(
        f"30-day readmission rate: "
        f"{test['readmitted_30d'].mean():.2%}"
    )

    return test

# Load selected model
def load_model():
    """
    Load the calibrated XGBoost model selected using
    validation data.

    The saved model wraps the trained XGBoost pipeline (fitted
    preprocessing + classifier) with a sigmoid calibration
    layer fitted on validation data.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Run src/train.py and src/calibrate.py before final evaluation."
        )

    model = joblib.load(
        MODEL_PATH
    )

    print(
        "\nLoaded selected model from:",
        MODEL_PATH,
    )

    return model

# Save final metrics
def save_metrics(
    classification_results,
    capacity_results,
    calibration_results,
):
    """
    Combine final test metrics into one CSV file.
    """

    results = {
        **classification_results,
        **capacity_results,
        "brier": calibration_results["brier"],
    }

    results_df = pd.DataFrame(
        [results]
    )

    output_path = (
        OUTPUT_DIR
        / "test_metrics.csv"
    )

    results_df.to_csv(
        output_path,
        index=False,
    )

    print(
        "\nFinal test metrics saved to:",
        output_path,
    )

    return results_df

# Run final evaluation
def main():
    # Make sure output directory exists

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load untouched test data

    test = load_test_data()

    # Separate predictors and target

    X_test, y_test = (
        separate_features_target(test)
    )

    # Apply deterministic feature engineering
    # The saved model pipeline handles learned preprocessing such as imputation, encoding, and scaling
    # engineer_features() must still be applied because it occurs before the fitted sklearn pipeline

    X_test = engineer_features(
        X_test
    )

    print(
        f"\nTest predictor fields after "
        f"feature engineering: {X_test.shape[1]}"
    )

    # Load the exact XGBoost model selected on validation

    model = load_model()

    # Cutoffs chosen on validation (not recomputed on test)
    cutoffs = load_cutoffs()

    print(
        f"\nRisk cutoffs from validation: "
        f"High >= {cutoffs['high']:.3f}, "
        f"Medium >= {cutoffs['medium']:.3f}"
    )

    # Generate test-set probabilities

    print(
        "\nGenerating predictions on the "
        "untouched test set..."
    )

    probabilities = (
        model.predict_proba(X_test)[:, 1]
    )

    # Classification and ranking performance

    print("\n========================================")
    print("FINAL CLASSIFICATION PERFORMANCE")
    print("========================================")

    classification_results = (
        classification_metrics(
            "XGBoost",
            y_test,
            probabilities,
            # Flag High + Medium tiers (top-20% cutoff from validation)
            threshold=cutoffs["medium"],
        )
    )

    # Capacity-based evaluation

    print("\n========================================")
    print("FINAL CAPACITY ANALYSIS")
    print("========================================")

    capacity_results = (
        capacity_metrics(
            "XGBoost",
            y_test,
            probabilities,
            # 10% and 20% are the planned capacities; 30–50% are
            # reported only to show the capacity trade-off
            capacities=(0.10, 0.20, 0.30, 0.40, 0.50),
        )
    )

    # Risk tiers using the validation cutoffs

    print("\n========================================")
    print("FINAL RISK TIERS")
    print("========================================")

    tiers = assign_tiers(
        probabilities,
        cutoffs["high"],
        cutoffs["medium"],
    )

    tier_summary = summarize_tiers(
        tiers,
        y_test,
        probabilities,
    )

    print(tier_summary.round(3).to_string())

    tier_path = (
        OUTPUT_DIR
        / "test_risk_tiers.csv"
    )

    tier_summary.to_csv(tier_path)

    print(
        "\nTest risk tiers saved to:",
        tier_path,
    )

    # Probability calibration

    print("\n========================================")
    print("FINAL PROBABILITY CALIBRATION")
    print("========================================")

    calibration_results = (
        calibration_metrics(
            "XGBoost",
            y_test,
            probabilities,
            n_bins=10,
        )
    )

    # Save calibration plot

    calibration_path = (
        OUTPUT_DIR
        / "test_calibration.png"
    )

    plot_calibration(
        [calibration_results],
        calibration_path,
        title="XGBoost Test-Set Calibration",
    )

    # Save final metrics

    results_df = save_metrics(
        classification_results,
        capacity_results,
        calibration_results,
    )

    # Display final summary

    print("\n========================================")
    print("FINAL TEST SUMMARY")
    print("========================================")

    print(
        results_df
        .set_index("model")
        .round(4)
    )

    # Check predefined project success criterion

    capture_20 = (
        capacity_results["capture_20"]
    )

    lift_20 = (
        capacity_results["lift_20"]
    )

    print("\n========================================")
    print("PROJECT SUCCESS CRITERION")
    print("========================================")

    print(
        f"Top-20% capture: "
        f"{capture_20:.2%}"
    )

    print(
        f"Top-20% lift: "
        f"{lift_20:.2f}x"
    )

    capture_goal_met = (
        capture_20 >= 0.30
    )

    lift_goal_met = (
        lift_20 >= 1.50
    )

    if (
        capture_goal_met
        and lift_goal_met
    ):
        print(
            "\nSUCCESS: The final model meets the "
            "predefined capacity-based success criterion."
        )
    else:
        print(
            "\nThe final model does not meet the "
            "predefined capacity-based success criterion "
            "on the held-out test set."
        )

    print(
        "\nFinal test-set evaluation complete."
    )


if __name__ == "__main__":
    main()