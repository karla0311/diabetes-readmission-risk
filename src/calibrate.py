from pathlib import Path
import joblib
import pandas as pd
from sklearn import isotonic
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import GroupShuffleSplit

from preprocessing import separate_features_target, engineer_features
from evaluation import (
    calibration_metrics,
    capacity_metrics,
    classification_metrics,
    plot_calibration,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"
SPLIT_DIR = PROJECT_DIR / "data" / "processed" / "splits"


def main():
    validation = pd.read_csv(SPLIT_DIR / "validation.csv", low_memory=False)
    groups = validation["patient_nbr"]

    X, y = separate_features_target(validation)
    X = engineer_features(X)

    model = joblib.load(MODEL_DIR / "xgboost.joblib")  # already trained

    # Split validation 50/50 by patient: "fit" half and "check" half
    splitter = GroupShuffleSplit(n_splits=1, train_size=0.5, random_state=42)
    fit_idx, check_idx = next(splitter.split(X, y, groups=groups))
    X_fit, y_fit = X.iloc[fit_idx], y.iloc[fit_idx]
    X_check, y_check = X.iloc[check_idx], y.iloc[check_idx]

    curves = []

    # Uncalibrated, for comparison
    p_raw = model.predict_proba(X_check)[:, 1]

    p_raw_calibration = calibration_metrics("Uncalibrated", y_check, p_raw)
    curves.append(p_raw_calibration)

    capacity_metrics("Uncalibrated", y_check, p_raw)
    brier_by_method = {}
    
    # Calibrate using both methods and compare
    for method in ["sigmoid", "isotonic"]:
        calibrated = CalibratedClassifierCV(FrozenEstimator(model), method=method)
       
        calibrated.fit(X_fit, y_fit)
        p_calibrated = calibrated.predict_proba(X_check)[:, 1]
        calibration_result = calibration_metrics(f"Calibrated ({method})", y_check, p_calibrated)
        curves.append(calibration_result)
        capacity_metrics(f"Calibrated ({method})", y_check, p_calibrated)

        brier_by_method[method] = calibration_result["brier"]

    plot_calibration(
        curves,
        OUTPUT_DIR / "calibration_comparison.png",
        title="XGBoost calibration (check half of validation)",
    )


    best_method = min(brier_by_method, key=brier_by_method.get)
     # Prefer sigmoid unless isotonic is clearly better: it keeps the ranking exact
    if brier_by_method["sigmoid"] - brier_by_method["isotonic"] < 0.001:
        best_method = "sigmoid"

    print(f"\nBest method: {best_method}")

    final = CalibratedClassifierCV(FrozenEstimator(model), method=best_method)
    final.fit(X, y)  # refit on ALL validation data
    joblib.dump(final, MODEL_DIR / "xgboost_calibrated.joblib")

if __name__ == "__main__":
    main()
