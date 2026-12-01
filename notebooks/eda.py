# Load the locally saved dataset
from pathlib import Path

import pandas as pd

project_dir = Path(__file__).resolve().parent.parent
data_path = project_dir / "data" / "raw" / "diabetes_130_us_hospitals.csv"

# Treat "?" as missing, while preserving literal values such as "None"
data = pd.read_csv(
    data_path,
    na_values=["?"],
    keep_default_na=False,
    low_memory=False,
)

print("Dataset shape:", data.shape)
print("Columns:", data.columns.tolist())

# Examine the original readmission outcome
print("\n--- Readmission counts ---")
print(data["readmitted"].value_counts(dropna=False))

print("\n--- Readmission percentages ---")
print(data["readmitted"].value_counts(normalize=True, dropna=False) * 100)

# Preview the binary target without changing or saving the dataset
early_readmission = data["readmitted"].eq("<30")
print("\nPercentage readmitted in fewer than 30 days:")
print(f"{early_readmission.mean() * 100:.2f}%")

# Section 3: Examine repeated patients
print("\n--- Patient and encounter counts ---")
print("Encounters:", len(data))
print("Unique patients:", data["patient_nbr"].nunique())
print("Duplicate encounter IDs:", data["encounter_id"].duplicated().sum())

encounters_per_patient = data.groupby("patient_nbr").size()

print("\nPatients with more than one encounter:")
print((encounters_per_patient > 1).sum())

print("\nEncounters per patient:")
print(encounters_per_patient.describe())

# Examine missing values
missing = (
    data.isna()
    .sum()
    .rename("missing_count")
    .to_frame()
)
missing["missing_percent"] = missing["missing_count"] / len(data) * 100

print("\n--- Columns with missing values ---")
print(
    missing[missing["missing_count"] > 0]
    .sort_values("missing_percent", ascending=False)
    .round(2)
)

# Inspect demographics and discharge dispositions
for column in ["race", "gender", "age", "discharge_disposition_id"]:
    print(f"\n--- {column} ---")
    print(data[column].value_counts(dropna=False))