# Subgroup performance analysis

from pathlib import Path

import joblib
import pandas as pd

from preprocessing import (
    engineer_features,
    separate_features_target,
)

from evaluation import (
    classification_metrics,
)

from risk_tiers import load_cutoffs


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

# Evaluate model performance within demographic groups
def evaluate_subgroups(
    data,
    probabilities,
    group_column,
):

    results = []

    # Flag patients at or above the top-20% cutoff chosen on
    # validation (the same rule used for the full test set).
    threshold = load_cutoffs()["medium"]

    print("\n========================================")
    print(f"SUBGROUP ANALYSIS: {group_column.upper()}")
    print("========================================")

    groups = (
        data[group_column]
        .fillna("Missing")
        .unique()
    )

    for group in sorted(
        groups,
        key=lambda x: str(x),
    ):

        if group == "Missing":
            mask = data[group_column].isna()
        else:
            mask = data[group_column] == group

        group_data = data.loc[mask]

        group_probabilities = probabilities[mask.to_numpy()]

        y_group = group_data[
            "readmitted_30d"
        ]

        n = len(group_data)
        positives = int(y_group.sum())
        prevalence = y_group.mean()

        print(f"\n--- {group_column}: {group} ---")
        print(f"Encounters: {n:,}")
        print(f"30-day readmissions: {positives:,}")
        print(
            f"Readmission rate: "
            f"{prevalence:.2%}"
        )

        # ROC-AUC requires both classes to be present.
        if y_group.nunique() < 2:
            print(
                "Skipping classification metrics: "
                "only one outcome class is present."
            )
            continue

        metrics = classification_metrics(
            f"{group_column}={group}",
            y_group,
            group_probabilities,
            threshold=threshold,
            verbose=False,
        )

        print(
            f"Precision: "
            f"{metrics['precision']:.4f}"
        )

        print(
            f"Recall: "
            f"{metrics['recall']:.4f}"
        )

        print(
            f"PR-AUC/AP: "
            f"{metrics['pr_auc']:.4f}"
        )

        print(
            f"ROC-AUC: "
            f"{metrics['roc_auc']:.4f}"
        )

        results.append({
            "demographic": group_column,
            "group": group,
            "encounters": n,
            "readmissions": positives,
            "readmission_rate": prevalence,
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "pr_auc": metrics["pr_auc"],
            "roc_auc": metrics["roc_auc"],
        })

    return results

# Run subgroup analysis
def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load test data

    test = pd.read_csv(
        TEST_DATA_PATH,
        low_memory=False,
    )

    print("========================================")
    print("FINAL TEST-SET SUBGROUP ANALYSIS")
    print("========================================")

    print(f"\nTest encounters: {len(test):,}")
    print(
        f"Unique patients: "
        f"{test['patient_nbr'].nunique():,}"
    )

    # Keep demographics before feature engineering

    demographic_data = test[
        [
            "age",
            "race",
            "gender",
            "readmitted_30d",
        ]
    ].copy()

    # Prepare model predictors

    X_test, y_test = (
        separate_features_target(test)
    )

    X_test = engineer_features(
        X_test
    )

    # Load locked model

    model = joblib.load(
        MODEL_PATH
    )

    probabilities = (
        model.predict_proba(X_test)[:, 1]
    )

    # Analyze demographic groups

    all_results = []

    for demographic in [
        "age",
        "race",
        "gender",
    ]:

        results = evaluate_subgroups(
            demographic_data,
            probabilities,
            demographic,
        )

        all_results.extend(results)

    # Save results

    results_df = pd.DataFrame(
        all_results
    )

    output_path = (
        OUTPUT_DIR
        / "subgroup_metrics.csv"
    )

    results_df.to_csv(
        output_path,
        index=False,
    )

    print(
        "\nSubgroup metrics saved to:",
        output_path,
    )

    print("\n========================================")
    print("SUBGROUP SUMMARY")
    print("========================================")

    print(
        results_df.round(4).to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()