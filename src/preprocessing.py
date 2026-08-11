"""
preprocessing.py
-----------------
Data loading and preprocessing utilities for the Water Potability
Classification project.

Original project note:
The original notebook filled missing values using `df.fillna(df.mean())`
computed on the *entire* dataset before splitting into train/test.
That leaks information from the test set into training (the test set
should never influence any statistic used to transform the training
data). This module fixes that: the mean used for imputation is
calculated on the training split only, then applied to both splits.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Project root is two levels up from this file (src/ -> project root)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "water_potability.csv"

FEATURE_COLUMNS = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]
TARGET_COLUMN = "Potability"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw water potability dataset from a CSV file."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place water_potability.csv "
            f"inside the data/ folder."
        )
    return pd.read_csv(path)


def get_missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return count and percentage of missing values per column."""
    missing_count = df.isnull().sum()
    missing_pct = (missing_count / len(df)) * 100
    summary = pd.DataFrame(
        {"missing_count": missing_count, "missing_percent": missing_pct.round(2)}
    )
    return summary[summary["missing_count"] > 0].sort_values(
        "missing_count", ascending=False
    )


def split_features_target(df: pd.DataFrame):
    """Separate the dataframe into features (X) and target (y)."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def train_test_split_data(X, y, test_size: float = 0.2, random_state: int = 42):
    """Stratified train/test split (stratified so both splits keep the
    same Potable / Not Potable ratio as the full dataset)."""
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def impute_missing_values(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """
    Fill missing values with the TRAINING SET mean only, then apply
    that same mean to the test set. This avoids the data leakage
    present in the original notebook (which used the full-dataset mean).

    Returns the imputed X_train, X_test, and the fitted means (so the
    same values can be reused at prediction time).
    """
    train_means = X_train.mean()
    X_train_imputed = X_train.fillna(train_means)
    X_test_imputed = X_test.fillna(train_means)
    return X_train_imputed, X_test_imputed, train_means


def prepare_data(path: Path = DATA_PATH, test_size: float = 0.2, random_state: int = 42):
    """
    Full, leak-free preprocessing pipeline:
    load -> split features/target -> train/test split -> impute (train-fit only).

    Returns X_train, X_test, y_train, y_test, train_means
    """
    df = load_data(path)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split_data(
        X, y, test_size=test_size, random_state=random_state
    )
    X_train, X_test, train_means = impute_missing_values(X_train, X_test)
    return X_train, X_test, y_train, y_test, train_means


if __name__ == "__main__":
    df = load_data()
    print("Dataset shape:", df.shape)
    print("\nMissing values:\n", get_missing_value_summary(df))
    print("\nTarget distribution:\n", df[TARGET_COLUMN].value_counts())
