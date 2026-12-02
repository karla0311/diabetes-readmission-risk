# Imports and project paths
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent

SPLIT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "splits"
)

# Define non-predictive columns
TARGET = "readmitted_30d"

DROP_COLUMNS = [
    "encounter_id",
    "patient_nbr",
    "readmitted",
]

# Load train, validation, and test splits
def load_splits():

    train = pd.read_csv(
        SPLIT_DIR / "train.csv",
        low_memory=False,
    )

    validation = pd.read_csv(
        SPLIT_DIR / "validation.csv",
        low_memory=False,
    )

    test = pd.read_csv(
        SPLIT_DIR / "test.csv",
        low_memory=False,
    )

    print("--- Loaded splits ---")
    print(f"Train: {train.shape}")
    print(f"Validation: {validation.shape}")
    print(f"Test: {test.shape}")

    return train, validation, test

# Separate predictors and target
def separate_features_target(data):

    X = data.drop(
        columns=DROP_COLUMNS + [TARGET]
    ).copy()

    y = data[TARGET].copy()

    return X, y

# Identify categorical and numerical features
CATEGORICAL_ID_COLUMNS = [
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
]

def identify_feature_types(X):

    categorical_columns = (
        X.select_dtypes(
            include=["object", "str", "category"]
        )
        .columns
        .tolist()
    )

    # Add categorical ID variables.
    for column in CATEGORICAL_ID_COLUMNS:
        if (
            column in X.columns
            and column not in categorical_columns
        ):
            categorical_columns.append(column)

    numerical_columns = [
        column
        for column in X.columns
        if column not in categorical_columns
    ]

    print("\n--- Feature types ---")
    print(
        f"Categorical features: "
        f"{len(categorical_columns)}"
    )
    print(
        f"Numerical features: "
        f"{len(numerical_columns)}"
    )

    print("\nCategorical:")
    print(categorical_columns)

    print("\nNumerical:")
    print(numerical_columns)

    return categorical_columns, numerical_columns

# Build preprocessing pipeline
def build_preprocessor(
    categorical_columns,
    numerical_columns,
):

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Missing",
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=55,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_columns,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            ),
        ]
    )

    return preprocessor


def get_category(code):
    if pd.isna(code):
        return "Missing"
    if code.startswith("V") or code.startswith("E"):
        return "Other"
    
    value = float(code)
    
    if 390 <= value < 460 or 785 <= value < 786:
        return "Circulatory"
    elif 460 <= value < 520 or 786 <= value < 787:
        return "Respiratory"
    elif 520 <= value < 580 or 787 <= value < 788:
        return "Digestive"
    elif 250 <= value < 251:
        return "Diabetes"
    elif 800 <= value < 1000:
        return "Injury"
    elif 710 <= value < 740:
        return "Musculoskeletal"
    elif 580 <= value < 630 or 788 <= value < 789:
        return "Genitourinary"
    elif 140 <= value < 240:   
        return "Neoplasms"
    else:
        return "Other"
    
def engineer_features(X):
    X = X.copy() 
    for column in ["diag_1", "diag_2", "diag_3"]:
        if column in X.columns:
            X[column] = X[column].apply(get_category)
    X = X.drop(columns=["weight"])
    return X

# Test preprocessing pipeline
def main():

    train, validation, test = load_splits()

    X_train, y_train = separate_features_target(
        train
    )
    X_train = engineer_features(X_train)
    
    X_train, y_train = separate_features_target(
    train
    )

    X_validation, y_validation = (
        separate_features_target(validation)
    )

    X_test, y_test = separate_features_target(
        test
    )

    # Apply the exact same deterministic feature engineering to every partition
    X_train = engineer_features(X_train)
    X_validation = engineer_features(X_validation)
    X_test = engineer_features(X_test)

    categorical_columns, numerical_columns = (
        identify_feature_types(X_train)
    )

    preprocessor = build_preprocessor(
        categorical_columns,
        numerical_columns,
    )

    print("\nFitting preprocessing pipeline...")

    # Fit ONLY using training data.
    preprocessor.fit(X_train)

    print("Transforming datasets...")

    X_train_processed = preprocessor.transform(
        X_train
    )

    X_validation_processed = (
        preprocessor.transform(X_validation)
    )

    X_test_processed = preprocessor.transform(
        X_test
    )

    print("\n--- Processed feature shapes ---")

    print(
        "Training:",
        X_train_processed.shape,
    )

    print(
        "Validation:",
        X_validation_processed.shape,
    )

    print(
        "Test:",
        X_test_processed.shape,
    )

    print("\nTarget shapes:")
    print("Training:", y_train.shape)
    print("Validation:", y_validation.shape)
    print("Test:", y_test.shape)

    print(
        "\nPreprocessing completed successfully."
    )


if __name__ == "__main__":
    main()