# Test-set comparison: final XGBoost vs. logistic-regression baseline
#
# Both models were locked (trained, tuned, selected) before the test set
# was used, so scoring the baseline here is a fair comparison, not model
# selection.
#
# A paired patient-level bootstrap resamples the SAME patients for both
# models in each round, so the confidence interval describes the
# difference between them directly.
#
# Only ranking metrics are compared (PR-AUC, ROC-AUC, capture, lift).
# These do not depend on calibration, so the uncalibrated logistic
# regression can be compared fairly with the calibrated XGBoost.

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from preprocessing import engineer_features, separate_features_target
from bootstrap import (
    N_BOOTSTRAPS,
    RANDOM_STATE,
    calculate_capacity,
    confidence_interval,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"
TEST_DATA_PATH = PROJECT_DIR / "data" / "processed" / "splits" / "test.csv"

MODELS = {
    "Logistic regression": MODEL_DIR / "logistic_regression.joblib",
    "XGBoost": MODEL_DIR / "xgboost_calibrated.joblib",
}

METRICS = ["pr_auc", "roc_auc", "capture_10", "lift_10", "capture_20", "lift_20"]


def ranking_metrics(y_true, y_prob):
    """Metrics that depend only on how patients are ranked."""

    capture_10, lift_10 = calculate_capacity(y_true, y_prob, capacity=0.10)
    capture_20, lift_20 = calculate_capacity(y_true, y_prob, capacity=0.20)

    return {
        "pr_auc": average_precision_score(y_true, y_prob),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "capture_10": capture_10,
        "lift_10": lift_10,
        "capture_20": capture_20,
        "lift_20": lift_20,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    test = pd.read_csv(TEST_DATA_PATH, low_memory=False)
    X_test, y_test = separate_features_target(test)
    X_test = engineer_features(X_test)
    y = y_test.to_numpy()

    probabilities = {
        name: joblib.load(path).predict_proba(X_test)[:, 1]
        for name, path in MODELS.items()
    }

    # ---- Point estimates on the full test set ----
    point = pd.DataFrame(
        {name: ranking_metrics(y, p) for name, p in probabilities.items()}
    ).T
    point.loc["Difference (XGB - LR)"] = (
        point.loc["XGBoost"] - point.loc["Logistic regression"]
    )

    print("========================================")
    print("TEST SET: XGBOOST VS. LOGISTIC REGRESSION")
    print("========================================")
    print(point.round(4).to_string())

    # ---- Paired patient-level bootstrap ----
    rng = np.random.default_rng(RANDOM_STATE)

    # Row positions of each patient's encounters, computed once
    patient_rows = list(test.groupby("patient_nbr", sort=False).indices.values())
    number_patients = len(patient_rows)

    p_lr = probabilities["Logistic regression"]
    p_xgb = probabilities["XGBoost"]

    differences = []

    print(f"\nRunning {N_BOOTSTRAPS:,} paired patient-level bootstrap samples...")

    for _ in range(N_BOOTSTRAPS):
        sampled = rng.integers(0, number_patients, size=number_patients)
        rows = np.concatenate([patient_rows[i] for i in sampled])

        y_sample = y[rows]
        if len(np.unique(y_sample)) < 2:
            continue

        lr = ranking_metrics(y_sample, p_lr[rows])
        xgb = ranking_metrics(y_sample, p_xgb[rows])

        differences.append({m: xgb[m] - lr[m] for m in METRICS})

    differences = pd.DataFrame(differences)

    # ---- Confidence intervals for the difference ----
    rows_out = []
    for metric in METRICS:
        lower, median, upper = confidence_interval(differences[metric])
        rows_out.append({
            "metric": metric,
            "logistic_regression": point.loc["Logistic regression", metric],
            "xgboost": point.loc["XGBoost", metric],
            "difference": point.loc["Difference (XGB - LR)", metric],
            "ci_lower": lower,
            "ci_upper": upper,
            # Share of bootstrap samples where XGBoost was better
            "share_xgb_better": (differences[metric] > 0).mean(),
            "significant": lower > 0 or upper < 0,
        })

    summary = pd.DataFrame(rows_out)

    print("\n========================================")
    print("DIFFERENCE (XGBOOST - LOGISTIC REGRESSION), 95% CI")
    print("========================================")
    print(summary.round(4).to_string(index=False))

    output_path = OUTPUT_DIR / "test_model_comparison.csv"
    summary.to_csv(output_path, index=False)
    print(f"\nSaved comparison to: {output_path}")


if __name__ == "__main__":
    main()
