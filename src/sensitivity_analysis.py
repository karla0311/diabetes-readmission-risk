# First-recorded-encounter sensitivity analysis
# Purpose:
# Evaluate whether the final XGBoost conclusions remain similar when each patient contributes only one encounter
# The dataset does not provide encounter dates. Therefore, the lowest encounter_id for each patient is used as a proxy for that patient's first recorded encounter
# This analysis does NOT retrain or modify the final model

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

from risk_tiers import load_cutoffs

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

TEST_DATA_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "splits"
    / "test.csv"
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

MAIN_TEST_METRICS_PATH = (
    OUTPUT_DIR
    / "test_metrics.csv"
)

# Load test data
def load_test_data():
    """
    Load the original held-out test set.
    """

    test = pd.read_csv(
        TEST_DATA_PATH,
        low_memory=False,
    )

    print("========================================")
    print("FIRST-ENCOUNTER SENSITIVITY ANALYSIS")
    print("========================================")

    print(
        f"\nOriginal test encounters: "
        f"{len(test):,}"
    )

    print(
        f"Original unique patients: "
        f"{test['patient_nbr'].nunique():,}"
    )

    return test

# Keep one encounter per patient
def select_first_recorded_encounter(test):
    """
    Keep the encounter with the lowest encounter_id for each
    patient.

    Important:
    encounter_id is documented as a unique encounter identifier,
    not an explicit date. Therefore, the lowest encounter_id is
    used only as a proxy for the first recorded encounter.
    """

    sensitivity = test.copy()

    # Make sure encounter_id sorts numerically
    sensitivity["encounter_id"] = pd.to_numeric(
        sensitivity["encounter_id"],
        errors="raise",
    )

    # Sort by patient and encounter ID
    sensitivity = sensitivity.sort_values(
        by=[
            "patient_nbr",
            "encounter_id",
        ]
    )

    # Keep the lowest encounter ID for each patient
    sensitivity = (
        sensitivity
        .drop_duplicates(
            subset="patient_nbr",
            keep="first",
        )
        .copy()
    )

    # Restore a clean sequential index
    sensitivity = sensitivity.reset_index(
        drop=True
    )

    print(
        f"\nSensitivity encounters: "
        f"{len(sensitivity):,}"
    )

    print(
        f"Sensitivity unique patients: "
        f"{sensitivity['patient_nbr'].nunique():,}"
    )

    # Each patient should now appear exactly once
    assert (
        len(sensitivity)
        == sensitivity["patient_nbr"].nunique()
    ), (
        "Sensitivity dataset should contain "
        "exactly one encounter per patient."
    )

    # It should equal the number of unique patients in the original test set
    assert (
        len(sensitivity)
        == test["patient_nbr"].nunique()
    ), (
        "Sensitivity dataset does not contain "
        "one row for every test patient."
    )

    print(
        "\nConfirmed: exactly one encounter "
        "per test patient."
    )

    return sensitivity

# Generate predictions
def generate_predictions(data):
    """
    Load the locked XGBoost model and generate predictions for
    the first-recorded-encounter sensitivity cohort.
    """

    X, y = separate_features_target(
        data
    )

    # Apply the same deterministic feature engineering used during training and final test evaluation
    X = engineer_features(
        X
    )

    print(
        f"\nPredictor fields after "
        f"feature engineering: {X.shape[1]}"
    )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Run src/train.py and src/calibrate.py before sensitivity analysis."
        )

    model = joblib.load(
        MODEL_PATH
    )

    print(
        "\nLoaded locked model from:",
        MODEL_PATH,
    )

    probabilities = (
        model.predict_proba(X)[:, 1]
    )

    return y, probabilities

# Run sensitivity metrics
def evaluate_sensitivity(
    y,
    probabilities,
):
    """
    Evaluate the locked XGBoost model on the one-encounter-
    per-patient sensitivity cohort.
    """

    print("\n========================================")
    print("SENSITIVITY CLASSIFICATION PERFORMANCE")
    print("========================================")

    classification_results = (
        classification_metrics(
            "XGBoost - first recorded encounter",
            y,
            probabilities,
            # Top-20% cutoff chosen on validation
            threshold=load_cutoffs()["medium"],
        )
    )

    print("\n========================================")
    print("SENSITIVITY CAPACITY ANALYSIS")
    print("========================================")

    capacity_results = (
        capacity_metrics(
            "XGBoost - first recorded encounter",
            y,
            probabilities,
            capacities=(0.10, 0.20),
        )
    )

    print("\n========================================")
    print("SENSITIVITY PROBABILITY CALIBRATION")
    print("========================================")

    calibration_results = (
        calibration_metrics(
            "XGBoost - first recorded encounter",
            y,
            probabilities,
            n_bins=10,
        )
    )

    return (
        classification_results,
        capacity_results,
        calibration_results,
    )

# Save calibration plot
def save_calibration_plot(
    calibration_results,
):

    calibration_path = (
        OUTPUT_DIR
        / "sensitivity_calibration.png"
    )

    plot_calibration(
        [calibration_results],
        calibration_path,
        title=(
            "XGBoost First-Recorded-Encounter "
            "Calibration"
        ),
    )

# Save sensitivity metrics
def save_metrics(
    classification_results,
    capacity_results,
    calibration_results,
):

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
        / "sensitivity_metrics.csv"
    )

    results_df.to_csv(
        output_path,
        index=False,
    )

    print(
        "\nSensitivity metrics saved to:",
        output_path,
    )

    return results_df

# Compare main test and sensitivity results
def compare_with_main_test(
    sensitivity_results,
):
    """
    Compare the one-encounter-per-patient results against the
    previously saved primary test-set results.
    """

    if not MAIN_TEST_METRICS_PATH.exists():

        print(
            "\nMain test metrics were not found, "
            "so the automatic comparison was skipped."
        )

        return

    main_results = pd.read_csv(
        MAIN_TEST_METRICS_PATH
    )

    # Metrics most relevant to the project's conclusions
    comparison_metrics = [
        "accuracy",
        "precision",
        "recall",
        "pr_auc",
        "roc_auc",
        "capture_10",
        "lift_10",
        "capture_20",
        "lift_20",
        "brier",
    ]

    rows = []

    for metric in comparison_metrics:

        if (
            metric not in main_results.columns
            or metric not in sensitivity_results.columns
        ):
            continue

        main_value = (
            main_results.iloc[0][metric]
        )

        sensitivity_value = (
            sensitivity_results.iloc[0][metric]
        )

        difference = (
            sensitivity_value
            - main_value
        )

        rows.append({
            "metric": metric,
            "main_test": main_value,
            "first_encounter": sensitivity_value,
            "difference": difference,
        })

    comparison = pd.DataFrame(
        rows
    )

    print("\n========================================")
    print("MAIN TEST VS. SENSITIVITY ANALYSIS")
    print("========================================")

    print(
        comparison
        .round(4)
        .to_string(index=False)
    )

    output_path = (
        OUTPUT_DIR
        / "sensitivity_comparison.csv"
    )

    comparison.to_csv(
        output_path,
        index=False,
    )

    print(
        "\nSensitivity comparison saved to:",
        output_path,
    )

# Check project success criterion
def check_success_criterion(
    capacity_results,
):

    capture_20 = (
        capacity_results["capture_20"]
    )

    lift_20 = (
        capacity_results["lift_20"]
    )

    print("\n========================================")
    print("SENSITIVITY SUCCESS CRITERION")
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
            "\nThe first-recorded-encounter "
            "sensitivity analysis also meets the "
            "predefined capacity-based success criterion."
        )

    else:

        print(
            "\nThe first-recorded-encounter "
            "sensitivity analysis does not meet the "
            "predefined capacity-based success criterion."
        )

# Main
def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load original held-out test set

    test = load_test_data()

    # Keep one encounter per patient

    sensitivity = (
        select_first_recorded_encounter(
            test
        )
    )

    print(
        f"\nObserved 30-day readmissions: "
        f"{sensitivity['readmitted_30d'].sum():,}"
    )

    print(
        f"30-day readmission rate: "
        f"{sensitivity['readmitted_30d'].mean():.2%}"
    )

    # Generate predictions from locked model

    y, probabilities = (
        generate_predictions(
            sensitivity
        )
    )

    # Evaluate sensitivity cohort

    (
        classification_results,
        capacity_results,
        calibration_results,
    ) = evaluate_sensitivity(
        y,
        probabilities,
    )

    # Save calibration plot

    save_calibration_plot(
        calibration_results
    )

    # Save sensitivity metrics

    sensitivity_results = save_metrics(
        classification_results,
        capacity_results,
        calibration_results,
    )

    # Compare with original final test results

    compare_with_main_test(
        sensitivity_results
    )

    # Check capacity success criterion

    check_success_criterion(
        capacity_results
    )

    print(
        "\nFirst-recorded-encounter "
        "sensitivity analysis complete."
    )


if __name__ == "__main__":
    main()