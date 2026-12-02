# Imports
import numpy as np
import pandas as pd
import matplotlib

# Save plots to files without needing a display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)

# All functions take true labels (0/1) and predicted
# probabilities for the positive class, so they can be
# reused for validation, test, subgroups, and bootstrap
# samples.

# Classification metrics
def classification_metrics(
    name,
    y_true,
    y_prob,
    threshold=0.5,
    verbose=True,
):
    """
    Threshold-based and ranking metrics.

    Predictions are positive when the predicted
    probability is at or above the threshold.
    """

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    predictions = (y_prob >= threshold).astype(int)

    accuracy = accuracy_score(
        y_true,
        predictions,
    )

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0,
    )

    pr_auc = average_precision_score(
        y_true,
        y_prob,
    )

    roc_auc = roc_auc_score(
        y_true,
        y_prob,
    )

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    if verbose:
        print(f"\n--- {name} ---")
        print(f"Threshold: {threshold:.4f}")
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
def capacity_metrics(
    name,
    y_true,
    y_prob,
    capacities=(0.10, 0.20),
    verbose=True,
):
    """
    Evaluate how many actual 30-day readmissions are captured
    when follow-up is limited to the highest-risk encounters.
    """

    ranking = pd.DataFrame({
        "actual": np.asarray(y_true),
        "risk": np.asarray(y_prob),
    })

    # Highest predicted risk first.
    ranking = ranking.sort_values(
        "risk",
        ascending=False,
    ).reset_index(drop=True)

    total_readmissions = ranking["actual"].sum()

    if verbose:
        print(f"\n--- {name}: Capacity analysis ---")
        print(
            f"Total observed 30-day readmissions: "
            f"{total_readmissions:,}"
        )

    results = {}

    for capacity in capacities:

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

        label = int(round(capacity * 100))

        if verbose:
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

        results[f"capture_{label}"] = capture_rate
        results[f"precision_{label}"] = precision_at_capacity
        results[f"lift_{label}"] = lift

    return results

# Probability calibration evaluation
def calibration_metrics(
    name,
    y_true,
    y_prob,
    n_bins=10,
    verbose=True,
):
    """
    Evaluate whether predicted probabilities correspond
    reasonably well to observed 30-day readmission rates.
    """

    brier = brier_score_loss(
        y_true,
        y_prob,
    )

    fraction_positive, mean_predicted = (
        calibration_curve(
            y_true,
            y_prob,
            n_bins=n_bins,
            strategy="quantile",
        )
    )

    if verbose:
        print(f"\n--- {name}: Calibration ---")
        print(f"Brier score: {brier:.4f}")

    return {
        "name": name,
        "brier": brier,
        "mean_predicted": mean_predicted,
        "fraction_positive": fraction_positive,
    }

# Calibration plot
def plot_calibration(
    calibration_results,
    path,
    title="Calibration",
):
    """
    Plot calibration curves for one or more models and
    save the figure to the given path.
    """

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
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
    )

    plt.close()

    print(
        "\nCalibration plot saved to:",
        path,
    )
