"""
predict.py
----------
Loads a trained model (already saved by train_models.py) and predicts
water potability for new input. Does NOT retrain anything.

Used directly by the Tkinter app (app/app.py).
"""

from pathlib import Path

import joblib
import pandas as pd

from preprocessing import BASE_DIR, FEATURE_COLUMNS

MODELS_DIR = BASE_DIR / "models"
DEFAULT_MODEL_NAME = "random_forest"  # best model by F1 score, see results/model_comparison.csv

# Reasonable real-world sanity ranges for each parameter, used only for
# input validation in the app (not for filtering/cleaning the dataset).
# ph is on the standard 0-14 scale; other ranges are generous bounds
# around plausible drinking-water measurements so the UI can catch
# obvious typos without rejecting legitimate edge-case values.
VALID_RANGES = {
    "ph": (0, 14),
    "Hardness": (0, 1000),
    "Solids": (0, 100000),
    "Chloramines": (0, 20),
    "Sulfate": (0, 1000),
    "Conductivity": (0, 2000),
    "Organic_carbon": (0, 50),
    "Trihalomethanes": (0, 200),
    "Turbidity": (0, 20),
}


def load_model(model_name: str = DEFAULT_MODEL_NAME, models_dir: Path = MODELS_DIR):
    path = models_dir / f"{model_name}.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found at {path}. Run src/train_models.py first."
        )
    return joblib.load(path)


def load_train_means(models_dir: Path = MODELS_DIR) -> pd.Series:
    path = models_dir / "train_means.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"train_means.joblib not found at {path}. Run src/train_models.py first."
        )
    return joblib.load(path)


def validate_inputs(values: dict) -> list:
    """
    Validate a dict of {feature_name: raw_string_or_number}.
    Returns a list of human-readable error messages (empty if valid).
    """
    errors = []
    for feature in FEATURE_COLUMNS:
        raw = values.get(feature, "")
        if raw is None or str(raw).strip() == "":
            errors.append(f"{feature} is required.")
            continue
        try:
            num = float(raw)
        except ValueError:
            errors.append(f"{feature} must be a number.")
            continue
        if num < 0:
            errors.append(f"{feature} cannot be negative.")
            continue
        low, high = VALID_RANGES[feature]
        if not (low <= num <= high):
            errors.append(f"{feature} looks out of a realistic range ({low}-{high}).")
    return errors


def predict_potability(values: dict, model=None, model_name: str = DEFAULT_MODEL_NAME) -> str:
    """
    values: dict of {feature_name: number} for all FEATURE_COLUMNS.
    Returns "Potable" or "Not Potable".
    Raises ValueError if inputs are invalid.
    """
    errors = validate_inputs(values)
    if errors:
        raise ValueError(" ".join(errors))

    if model is None:
        model = load_model(model_name)

    row = pd.DataFrame([[float(values[f]) for f in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    prediction = model.predict(row)[0]
    return "Potable" if prediction == 1 else "Not Potable"


if __name__ == "__main__":
    # Example usage with a sample row from the dataset.
    sample = {
        "ph": 7.0,
        "Hardness": 200.0,
        "Solids": 20000.0,
        "Chloramines": 7.0,
        "Sulfate": 330.0,
        "Conductivity": 420.0,
        "Organic_carbon": 14.0,
        "Trihalomethanes": 66.0,
        "Turbidity": 4.0,
    }
    result = predict_potability(sample)
    print(f"Prediction: {result}")
