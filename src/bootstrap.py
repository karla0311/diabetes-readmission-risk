# Patient-level bootstrap confidence intervals
# Resampling is performed by patient rather than encounter because individual patients may have multiple correlated hospital encounters

# Imports
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    recall_score,
    roc_auc_score,
)

from preprocessing import (
    engineer_features,
    separate_features_target,
)

from risk_tiers import load_cutoffs

# Project paths and settings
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

RANDOM_STATE = 42

N_BOOTSTRAPS = 1000

# Top-20% cutoff chosen on validation by risk_tiers.py
CLASSIFICATION_THRESHOLD = load_cutoffs()["medium"]

CAPACITY = 0.20

# Load test data and generate locked model predictions
def load_test_predictions():

    test = pd.read_csv(
        TEST_DATA_PATH,
        low_memory=False,
    )

    X_test, y_test = (
        separate_features_target(test)
    )

    X_test = engineer_features(
        X_test
    )

    model = joblib.load(
        MODEL_PATH
    )

    probabilities = (
        model.predict_proba(X_test)[:, 1]
    )

    # Store everything needed for bootstrap resampling
    bootstrap_data = pd.DataFrame({
        "patient_nbr": test["patient_nbr"].to_numpy(),
        "gender": test["gender"].to_numpy(),
        "actual": y_test.to_numpy(),
        "probability": probabilities,
    })

    print("========================================")
    print("PATIENT-LEVEL BOOTSTRAP")
    print("========================================")

    print(
        f"\nTest encounters: "
        f"{len(bootstrap_data):,}"
    )

    print(
        f"Unique patients: "
        f"{bootstrap_data['patient_nbr'].nunique():,}"
    )

    return bootstrap_data

# Calculate capacity-based metrics
def calculate_capacity(
    y_true,
    y_prob,
    capacity=0.20,
):

    ranking = pd.DataFrame({
        "actual": np.asarray(y_true),
        "risk": np.asarray(y_prob),
    })

    ranking = ranking.sort_values(
        "risk",
        ascending=False,
    ).reset_index(drop=True)

    total_readmissions = (
        ranking["actual"].sum()
    )

    number_selected = int(
        len(ranking) * capacity
    )

    # Make sure at least one encounter is selected
    number_selected = max(
        number_selected,
        1,
    )

    selected = ranking.iloc[
        :number_selected
    ]

    captured = (
        selected["actual"].sum()
    )

    capture_rate = (
        captured / total_readmissions
    )

    lift = (
        capture_rate / capacity
    )

    return capture_rate, lift

# Calculate metrics for one bootstrap sample
def calculate_bootstrap_metrics(sample):

    y_true = sample["actual"].to_numpy()

    y_prob = sample[
        "probability"
    ].to_numpy()

    predictions = (
        y_prob >= CLASSIFICATION_THRESHOLD
    ).astype(int)

    # Ranking metrics
    pr_auc = average_precision_score(
        y_true,
        y_prob,
    )

    roc_auc = roc_auc_score(
        y_true,
        y_prob,
    )

    # Capacity metrics.
    capture_20, lift_20 = (
        calculate_capacity(
            y_true,
            y_prob,
            capacity=CAPACITY,
        )
    )

    # Gender recall difference
    # Positive value = female recall > male recall
    # Negative value = male recall > female recall

    female_mask = (
        sample["gender"] == "Female"
    ).to_numpy()

    male_mask = (
        sample["gender"] == "Male"
    ).to_numpy()

    female_recall = recall_score(
        y_true[female_mask],
        predictions[female_mask],
        zero_division=0,
    )

    male_recall = recall_score(
        y_true[male_mask],
        predictions[male_mask],
        zero_division=0,
    )

    recall_difference = (
        female_recall - male_recall
    )

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "capture_20": capture_20,
        "lift_20": lift_20,
        "female_recall": female_recall,
        "male_recall": male_recall,
        "recall_difference": recall_difference,
    }

# Patient-level bootstrap
def run_bootstrap(data):

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    patient_ids = (
        data["patient_nbr"]
        .drop_duplicates()
        .to_numpy()
    )

    number_patients = len(
        patient_ids
    )

    # Pre-group encounters so repeated bootstrap sampling does not repeatedly filter the entire dataframe
    patient_groups = {
        patient_id: group
        for patient_id, group
        in data.groupby(
            "patient_nbr",
            sort=False,
        )
    }

    bootstrap_results = []

    print(
        f"\nRunning {N_BOOTSTRAPS:,} "
        "patient-level bootstrap samples..."
    )

    for bootstrap_number in range(
        N_BOOTSTRAPS
    ):

        sampled_patients = rng.choice(
            patient_ids,
            size=number_patients,
            replace=True,
        )

        # A patient sampled multiple times must contribute all of their encounters multiple times
        sampled_groups = [
            patient_groups[patient_id]
            for patient_id
            in sampled_patients
        ]

        sample = pd.concat(
            sampled_groups,
            ignore_index=True,
        )

        # Extremely unlikely, but protect ROC-AUC against samples containing only one outcome class
        if sample["actual"].nunique() < 2:
            continue

        metrics = (
            calculate_bootstrap_metrics(
                sample
            )
        )

        metrics["bootstrap"] = (
            bootstrap_number + 1
        )

        bootstrap_results.append(
            metrics
        )

        # Progress update every 100 samples
        if (
            bootstrap_number + 1
        ) % 100 == 0:

            print(
                f"Completed "
                f"{bootstrap_number + 1:,}"
                f"/{N_BOOTSTRAPS:,}"
            )

    return pd.DataFrame(
        bootstrap_results
    )

# Calculate percentile confidence intervals
def confidence_interval(
    values,
):

    lower = np.percentile(
        values,
        2.5,
    )

    estimate = np.median(
        values
    )

    upper = np.percentile(
        values,
        97.5,
    )

    return (
        lower,
        estimate,
        upper,
    )

# Summarize bootstrap results
def summarize_results(
    bootstrap_results,
):

    metrics = [
        "pr_auc",
        "roc_auc",
        "capture_20",
        "lift_20",
        "female_recall",
        "male_recall",
        "recall_difference",
    ]

    summary = []

    print("\n========================================")
    print("95% BOOTSTRAP CONFIDENCE INTERVALS")
    print("========================================")

    for metric in metrics:

        lower, estimate, upper = (
            confidence_interval(
                bootstrap_results[
                    metric
                ]
            )
        )

        summary.append({
            "metric": metric,
            "bootstrap_median": estimate,
            "ci_lower": lower,
            "ci_upper": upper,
        })

        print(f"\n{metric}:")
        print(
            f"Bootstrap median: "
            f"{estimate:.4f}"
        )
        print(
            f"95% CI: "
            f"[{lower:.4f}, "
            f"{upper:.4f}]"
        )

    return pd.DataFrame(
        summary
    )

# Run bootstrap analysis
def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Generate locked test predictions

    data = load_test_predictions()

    # Run patient-level bootstrap

    bootstrap_results = (
        run_bootstrap(data)
    )

    # Calculate confidence intervals

    summary = summarize_results(
        bootstrap_results
    )

    # Save individual bootstrap samples

    bootstrap_path = (
        OUTPUT_DIR
        / "bootstrap_samples.csv"
    )

    bootstrap_results.to_csv(
        bootstrap_path,
        index=False,
    )

    # Save confidence interval summary

    summary_path = (
        OUTPUT_DIR
        / "bootstrap_confidence_intervals.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print(
        "\nBootstrap samples saved to:",
        bootstrap_path,
    )

    print(
        "Confidence intervals saved to:",
        summary_path,
    )

    print(
        "\nPatient-level bootstrap complete."
    )


if __name__ == "__main__":
    main()

