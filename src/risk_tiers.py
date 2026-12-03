from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from preprocessing import separate_features_target, engineer_features
from evaluation import classification_metrics

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"
SPLIT_DIR = PROJECT_DIR / "data" / "processed" / "splits"

CUTOFFS_PATH = MODEL_DIR / "risk_cutoffs.json"

# Capacity levels from the README: top 10% = High, next 10% = Medium
HIGH_CAPACITY = 0.10
MEDIUM_CAPACITY = 0.20


def load_cutoffs():
    """
    Load the risk cutoffs chosen on validation by this script.

    The test-set scripts reuse these exact numbers instead of
    recomputing them, as a hospital would set cutoffs once and
    then apply them to new patients.
    """

    if not CUTOFFS_PATH.exists():
        raise FileNotFoundError(
            f"Risk cutoffs not found: {CUTOFFS_PATH}\n"
            "Run src/calibrate.py and then src/risk_tiers.py first."
        )

    with open(CUTOFFS_PATH) as f:
        return json.load(f)


def assign_tiers(probabilities, high_cutoff, medium_cutoff):
    """Label each patient High / Medium / Low using fixed cutoffs."""

    probabilities = np.asarray(probabilities)

    # Order matters: every High patient also passes the Medium test,
    # so High must be checked first.
    return np.select(
        [
            probabilities >= high_cutoff,
            probabilities >= medium_cutoff,
        ],
        ["High", "Medium"],
        default="Low",
    )


def summarize_tiers(tiers, y_true, probabilities):
    """One row per tier: size, readmissions, observed vs. predicted rate."""

    df = pd.DataFrame({
        "tier": tiers,
        "actual": np.asarray(y_true),
        "risk": np.asarray(probabilities),
    })

    summary = (
        df.groupby("tier")
        .agg(
            patients=("actual", "count"),
            readmissions=("actual", "sum"),
            observed_rate=("actual", "mean"),
            mean_predicted=("risk", "mean"),
            min_predicted=("risk", "min"),
            max_predicted=("risk", "max"),
        )
        .reindex(["High", "Medium", "Low"])
    )

    summary["share_of_patients"] = (
        summary["patients"] / summary["patients"].sum()
    )
    summary["share_of_readmissions"] = (
        summary["readmissions"] / summary["readmissions"].sum()
    )

    return summary


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    validation = pd.read_csv(SPLIT_DIR / "validation.csv", low_memory=False)
    X, y = separate_features_target(validation)
    X = engineer_features(X)

    model = joblib.load(MODEL_DIR / "xgboost_calibrated.joblib")
    p = model.predict_proba(X)[:, 1]

    # Cutoffs: the risk scores at the 90th and 80th percentiles
    high_cutoff = np.quantile(p, 1 - HIGH_CAPACITY)
    medium_cutoff = np.quantile(p, 1 - MEDIUM_CAPACITY)

    print("--- Risk cutoffs (from validation) ---")
    print(f"High   (top 10%): predicted risk >= {high_cutoff:.3f}")
    print(f"Medium (top 20%): predicted risk >= {medium_cutoff:.3f}")

    tiers = assign_tiers(p, high_cutoff, medium_cutoff)

    summary = summarize_tiers(tiers, y, p)

    print("\n--- Risk tiers (validation) ---")
    print(summary.round(3).to_string())

    summary.to_csv(OUTPUT_DIR / "validation_risk_tiers.csv")

    # Decision threshold = top-20% cutoff instead of 0.5:
    # "flagged for follow-up" means High or Medium tier.
    classification_metrics(
        "XGBoost (calibrated, top-20% threshold)",
        y,
        p,
        threshold=medium_cutoff,
    )

    # Save the cutoffs so the test evaluation reuses the same numbers
    with open(CUTOFFS_PATH, "w") as f:
        json.dump(
            {
                "high": float(high_cutoff),
                "medium": float(medium_cutoff),
            },
            f,
            indent=2,
        )

    print(f"\nSaved cutoffs to: {CUTOFFS_PATH}")


if __name__ == "__main__":
    main()
