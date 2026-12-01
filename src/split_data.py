# Imports and project paths
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DATA_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "eligible_encounters.csv"
)

SPLIT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "splits"
)

RANDOM_STATE = 42

# Load processed data
def load_data():
    """Load the eligible encounter cohort."""

    data = pd.read_csv(
        PROCESSED_DATA_PATH,
        low_memory=False,
    )

    print(f"Eligible encounters: {len(data):,}")
    print(
        f"Unique patients: "
        f"{data['patient_nbr'].nunique():,}"
    )

    return data

# Create patient-level train/validation/test splits
def split_data(data):
    """
    Split encounters by patient.

    Approximately:
        70% training
        15% validation
        15% testing

    GroupShuffleSplit ensures encounters belonging to the
    same patient stay in the same partition.
    """

    # First split:
    # 70% train and 30% temporary validation/test set.
    first_split = GroupShuffleSplit(
        n_splits=1,
        train_size=0.70,
        random_state=RANDOM_STATE,
    )

    train_idx, temp_idx = next(
        first_split.split(
            data,
            groups=data["patient_nbr"],
        )
    )

    train = data.iloc[train_idx].copy()
    temp = data.iloc[temp_idx].copy()

    # Second split:
    # Divide the remaining 30% equally into validation/test.
    second_split = GroupShuffleSplit(
        n_splits=1,
        train_size=0.50,
        random_state=RANDOM_STATE,
    )

    val_idx, test_idx = next(
        second_split.split(
            temp,
            groups=temp["patient_nbr"],
        )
    )

    validation = temp.iloc[val_idx].copy()
    test = temp.iloc[test_idx].copy()

    return train, validation, test

# Check for patient leakage
def validate_splits(train, validation, test):
    """Verify that patients do not overlap across splits."""

    train_patients = set(train["patient_nbr"])
    validation_patients = set(validation["patient_nbr"])
    test_patients = set(test["patient_nbr"])

    train_val_overlap = (
        train_patients & validation_patients
    )

    train_test_overlap = (
        train_patients & test_patients
    )

    val_test_overlap = (
        validation_patients & test_patients
    )

    assert len(train_val_overlap) == 0, (
        "Patient leakage between train and validation."
    )

    assert len(train_test_overlap) == 0, (
        "Patient leakage between train and test."
    )

    assert len(val_test_overlap) == 0, (
        "Patient leakage between validation and test."
    )

    print("\n--- Leakage check ---")
    print("Train/validation overlap:", len(train_val_overlap))
    print("Train/test overlap:", len(train_test_overlap))
    print("Validation/test overlap:", len(val_test_overlap))

    print("\nNo patient leakage detected.")

# Report split statistics
def report_split(name, split):
    """Print basic information about one data split."""

    encounters = len(split)
    patients = split["patient_nbr"].nunique()

    positive_count = split["readmitted_30d"].sum()

    positive_rate = (
        split["readmitted_30d"].mean() * 100
    )

    print(f"\n--- {name} ---")
    print(f"Encounters: {encounters:,}")
    print(f"Patients: {patients:,}")
    print(
        f"30-day readmissions: "
        f"{positive_count:,}"
    )
    print(
        f"30-day readmission rate: "
        f"{positive_rate:.2f}%"
    )

def report_all_splits(train, validation, test):
    """Display statistics for all three partitions."""

    report_split("Training set", train)
    report_split("Validation set", validation)
    report_split("Test set", test)

# Save splits locally
def save_splits(train, validation, test):
    """Save train, validation, and test sets."""

    SPLIT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train.to_csv(
        SPLIT_DIR / "train.csv",
        index=False,
    )

    validation.to_csv(
        SPLIT_DIR / "validation.csv",
        index=False,
    )

    test.to_csv(
        SPLIT_DIR / "test.csv",
        index=False,
    )

    print("\nSaved data splits to:")
    print(SPLIT_DIR)

# Run patient-level splitting
def main():

    data = load_data()

    train, validation, test = split_data(data)

    validate_splits(
        train,
        validation,
        test,
    )

    report_all_splits(
        train,
        validation,
        test,
    )

    save_splits(
        train,
        validation,
        test,
    )


if __name__ == "__main__":
    main()