"""
streamlit_app.py
-----------------
A Streamlit web interface for the existing, already-trained Random Forest
water potability model.

This does NOT retrain anything and does NOT duplicate the prediction
logic: it imports and reuses the same `src/predict.py` and
`src/preprocessing.py` modules that `app/app.py` (the Tkinter app) uses,
so both interfaces stay guaranteed-consistent with each other and with
how the model was actually trained.

Run locally:
    streamlit run app/streamlit_app.py

Deploy on Streamlit Community Cloud by pointing it at this file's path
(app/streamlit_app.py) in this repository -- see README.md for the full
walkthrough.
"""

import sys
from pathlib import Path

import streamlit as st

# --------------------------------------------------------------------- #
# Make src/ importable, the same way app/app.py does, using a path
# relative to this file (portable across machines and Streamlit Cloud --
# no hardcoded local paths).
# --------------------------------------------------------------------- #
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from predict import (  # noqa: E402
    DEFAULT_MODEL_NAME,
    VALID_RANGES,
    load_model,
    load_train_means,
    predict_potability,
    validate_inputs,
)
from preprocessing import FEATURE_COLUMNS  # noqa: E402

# --------------------------------------------------------------------- #
# Display metadata only (labels/units/help text for the UI). This does
# not affect preprocessing, feature order, or the model in any way --
# it's purely cosmetic on top of the existing FEATURE_COLUMNS list.
# --------------------------------------------------------------------- #
FEATURE_DISPLAY = {
    "ph": {"label": "pH", "unit": "0-14 scale", "step": 0.01, "help": "Acidity/alkalinity of the water."},
    "Hardness": {"label": "Hardness", "unit": "mg/L", "step": 0.01, "help": "Capacity of water to precipitate soap, caused by calcium/magnesium."},
    "Solids": {"label": "Total Dissolved Solids", "unit": "mg/L", "step": 0.01, "help": "Total dissolved solids in the water."},
    "Chloramines": {"label": "Chloramines", "unit": "mg/L", "step": 0.01, "help": "Disinfectant concentration."},
    "Sulfate": {"label": "Sulfate", "unit": "mg/L", "step": 0.01, "help": "Sulfate concentration."},
    "Conductivity": {"label": "Conductivity", "unit": "\u03bcS/cm", "step": 0.01, "help": "Electrical conductivity of the water."},
    "Organic_carbon": {"label": "Organic Carbon", "unit": "mg/L", "step": 0.01, "help": "Total organic carbon."},
    "Trihalomethanes": {"label": "Trihalomethanes", "unit": "\u03bcg/L", "step": 0.01, "help": "Disinfection byproduct concentration."},
    "Turbidity": {"label": "Turbidity", "unit": "NTU", "step": 0.01, "help": "Cloudiness of the water."},
}

st.set_page_config(
    page_title="Water Potability Prediction",
    page_icon="\U0001F4A7",
    layout="centered",
)


@st.cache_resource(show_spinner=False)
def get_model():
    """Load the existing trained model once per session (never retrains)."""
    return load_model(DEFAULT_MODEL_NAME)


@st.cache_resource(show_spinner=False)
def get_train_means():
    """Load the training-set means used for imputation, same as training."""
    return load_train_means()


def main() -> None:
    st.title("\U0001F4A7 Water Potability Prediction")
    st.caption(
        "A web interface for the trained Random Forest model from the "
        "[Water Potability Classification](.) project. Enter the 9 "
        "water-quality parameters below to get a live prediction from the "
        "existing model -- nothing is retrained here."
    )

    # Load the model and training means, handling a missing file gracefully
    # instead of letting the app crash.
    model = None
    train_means = None
    model_error = None
    try:
        model = get_model()
    except FileNotFoundError as exc:
        model_error = str(exc)

    try:
        train_means = get_train_means()
    except FileNotFoundError:
        train_means = None  # optional -- only used to pre-fill defaults

    if model_error:
        st.error(
            f"Could not load the trained model: {model_error}\n\n"
            "Make sure `models/random_forest.joblib` exists in the "
            "repository (run `python src/train_models.py` to generate it)."
        )
        st.stop()

    st.subheader("Enter Water Quality Parameters")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        values = {}
        for i, feature in enumerate(FEATURE_COLUMNS):
            meta = FEATURE_DISPLAY[feature]
            low, high = VALID_RANGES[feature]
            # Pre-fill with the actual training-set mean when available,
            # so the form starts on a realistic, working example -- this
            # uses models/train_means.joblib, the real fitted values, not
            # invented numbers.
            default = float(train_means[feature]) if train_means is not None else (low + high) / 2

            target_col = col1 if i % 2 == 0 else col2
            with target_col:
                values[feature] = st.number_input(
                    f"{meta['label']} ({meta['unit']})",
                    min_value=float(low),
                    max_value=float(high),
                    value=round(default, 2),
                    step=meta["step"],
                    help=meta["help"],
                )

        submitted = st.form_submit_button("Predict", use_container_width=True, type="primary")

    if submitted:
        errors = validate_inputs(values)
        if errors:
            st.error("Please fix the following:\n\n" + "\n".join(f"- {e}" for e in errors))
            return

        try:
            result = predict_potability(values, model=model)
        except Exception as exc:  # defensive: never let the app crash on predict
            st.error(f"Prediction failed: {exc}")
            return

        if result == "Potable":
            st.success("### \u2705 Potable Water")
        else:
            st.error("### \u274c Not Potable Water")

        with st.expander("Values used for this prediction"):
            st.table(
                {FEATURE_DISPLAY[f]["label"]: [values[f]] for f in FEATURE_COLUMNS}
            )

    st.divider()
    st.caption(
        f"Model: {DEFAULT_MODEL_NAME.replace('_', ' ').title()} "
        "(pre-trained, loaded from `models/random_forest.joblib`, not retrained here). "
        "See the project README for model evaluation details and limitations."
    )


if __name__ == "__main__":
    main()
