# Initial inspection of the downloaded dataset.
# Run from the project root: python notebooks/data_inspection.py
import sys
from pathlib import Path

# Make the src package importable when running this script directly.
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.data import RAW_DATA_PATH, download_raw

# Download dataset 296 from UCI (skipped if already saved locally).
download_raw()

data = pd.read_csv(
    RAW_DATA_PATH,
    na_values=["?"],
    keep_default_na=False,
    low_memory=False,
)

print("Dataset shape:", data.shape)

# Inspect the available fields, especially patient and encounter identifiers.
print("\nColumns:")
print(data.columns.tolist())

print("\nFirst five rows:")
print(data.head())

# Check the original outcome categories and patient repetition.
print("\nOriginal readmission categories:")
print(data["readmitted"].value_counts(dropna=False))

print("\nNumber of unique patients:", data["patient_nbr"].nunique())
print("Number of encounters:", len(data))
print("Duplicate encounter IDs:", data["encounter_id"].duplicated().sum())

print("\nData types and non-null counts:")
data.info()
