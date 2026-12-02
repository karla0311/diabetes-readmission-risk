# Imports and project paths
from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

PROJECT_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "diabetes_130_us_hospitals.csv"
)

PROCESSED_DATA_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "eligible_encounters.csv"
)

UCI_DATASET_ID = 296

REQUIRED_COLUMNS = {
    "patient_nbr",
    "encounter_id",
    "readmitted",
}

# Download raw data from UCI
def download_raw(force=False):
    """
    Download the Diabetes 130-US Hospitals dataset from the
    UCI Machine Learning Repository and save it locally.

    Skips the download if the file already exists,
    unless force=True.
    """

    if RAW_DATA_PATH.exists() and not force:
        print(f"Raw data already exists: {RAW_DATA_PATH}")
        return RAW_DATA_PATH

    print("Downloading dataset from UCI...")

    diabetes = fetch_ucirepo(id=UCI_DATASET_ID)

    # UCI separates predictors and targets.
    features = diabetes.data.features.copy()
    targets = diabetes.data.targets.copy()
    ids = diabetes.data.ids

    # Combine fields using their original row indexes.
    parts = [features, targets]

    if ids is not None:
        # Avoid duplicate columns if an ID is already in features.
        new_id_columns = [
            column
            for column in ids.columns
            if column not in features.columns
        ]

        if new_id_columns:
            parts.append(ids[new_id_columns])

    data = pd.concat(parts, axis=1)

    # Verify the fields needed for the project are available.
    missing_columns = REQUIRED_COLUMNS - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}. "
            "Inspect the UCI download before continuing."
        )

    assert len(data) == len(features), (
        "Unexpected row count after combining data."
    )

    assert data.columns.is_unique, (
        "Duplicate column names found."
    )

    # The .gitignore excludes this file.
    RAW_DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    data.to_csv(
        RAW_DATA_PATH,
        index=False,
    )

    print(f"Downloaded shape: {data.shape}")
    print(f"Saved raw data to: {RAW_DATA_PATH}")

    return RAW_DATA_PATH

# Load raw data
def load_raw():
    """Load the raw diabetes hospital dataset."""

    # Treat "?" as missing, while preserving literal values
    # such as "None".
    data = pd.read_csv(
        RAW_DATA_PATH,
        na_values=["?"],
        keep_default_na=False,
        low_memory=False,
    )

    print(f"Original encounters: {len(data):,}")
    print(f"Original patients: {data['patient_nbr'].nunique():,}")

    return data

# Remove ineligible discharge dispositions
INELIGIBLE_DISCHARGE_IDS = {11, 13, 14, 19, 20, 21}

def remove_ineligible_encounters(data):
    """
    Remove encounters where discharge disposition indicates
    death or hospice care.
    """

    data = data.copy()

    before_encounters = len(data)
    before_patients = data["patient_nbr"].nunique()

    data = data[
        ~data["discharge_disposition_id"].isin(
            INELIGIBLE_DISCHARGE_IDS
        )
    ].copy()

    removed_encounters = before_encounters - len(data)
    removed_patients = (
        before_patients - data["patient_nbr"].nunique()
    )

    print("\n--- Cohort exclusions ---")
    print(f"Removed encounters: {removed_encounters:,}")
    print(f"Removed patients: {removed_patients:,}")
    print(f"Eligible encounters: {len(data):,}")
    print(
        f"Eligible patients: "
        f"{data['patient_nbr'].nunique():,}"
    )

    return data

# Create binary 30-day readmission target
def create_target(data):
    """Create the binary early-readmission target."""

    data = data.copy()

    expected_labels = {"<30", ">30", "NO"}
    observed_labels = set(data["readmitted"].dropna().unique())

    unexpected_labels = observed_labels - expected_labels

    if unexpected_labels:
        raise ValueError(
            f"Unexpected readmitted labels: {unexpected_labels}"
        )

    data["readmitted_30d"] = (
        data["readmitted"] == "<30"
    ).astype(int)

    print("\n--- Binary target ---")
    print(data["readmitted_30d"].value_counts())

    print("\n--- Binary target percentages ---")
    print(
        (
            data["readmitted_30d"]
            .value_counts(normalize=True)
            .sort_index()
            * 100
        ).round(2)
    )

    return data

# Validate processed cohort
def validate_data(data):
    """Run basic checks on the processed dataset."""

    assert data["encounter_id"].is_unique, (
        "Encounter IDs should be unique."
    )

    assert set(data["readmitted_30d"].unique()) <= {0, 1}, (
        "Target must contain only 0 and 1."
    )

    assert not data["discharge_disposition_id"].isin(
        INELIGIBLE_DISCHARGE_IDS
    ).any(), "Ineligible discharge records remain."

    assert data["readmitted_30d"].notna().all(), (
        "Target contains missing values."
    )

    print("\nAll validation checks passed.")

# Save processed cohort
def save_data(data):
    """Save processed data locally."""

    PROCESSED_DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    data.to_csv(
        PROCESSED_DATA_PATH,
        index=False,
    )

    print(
        "\nProcessed data saved to:",
        PROCESSED_DATA_PATH
    )

# Build the eligible cohort from raw data
def build_cohort():

    data = load_raw()

    data = remove_ineligible_encounters(data)

    data = create_target(data)

    validate_data(data)

    save_data(data)

    return data

# Download data and build cohort
def main():

    download_raw()

    build_cohort()


if __name__ == "__main__":
    main()
