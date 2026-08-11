"""
app.py
------
Tkinter desktop application for the Water Potability Classification
project. Loads the already-trained model (does not retrain) and lets
a user enter the 9 water-quality parameters to get a prediction.

Changes from the original notebook version:
- Removed the hardcoded Windows background image path
  (C:\\Users\\91886\\Downloads\\2.jpg), which crashed the app on any
  machine other than the original author's. The app now uses a plain
  themed background instead.
- Added real input validation (empty fields, non-numeric values,
  negative values, unrealistic ranges) with user-friendly error
  messages, via src/predict.py's validate_inputs().
- Fixed a label-mapping bug: the original code mapped
  prediction == 0 -> "Potable", but in this dataset Potability == 1
  means potable. This is corrected here.
"""

import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

# Allow running this file directly (adds src/ to the import path)
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from predict import DEFAULT_MODEL_NAME, load_model, predict_potability, validate_inputs  # noqa: E402
from preprocessing import FEATURE_COLUMNS  # noqa: E402

BG_COLOR = "#eaf4fb"
ACCENT_COLOR = "#1f6f8b"


class WaterPotabilityApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Water Potability Prediction")
        self.root.configure(bg=BG_COLOR)
        self.root.resizable(False, False)

        self.model = None
        self.model_load_error = None
        try:
            self.model = load_model(DEFAULT_MODEL_NAME)
        except FileNotFoundError as e:
            self.model_load_error = str(e)

        self.entries = {}
        self._build_ui()

    def _build_ui(self):
        title = tk.Label(
            self.root,
            text="Water Potability Prediction",
            font=("Segoe UI", 16, "bold"),
            bg=BG_COLOR,
            fg=ACCENT_COLOR,
        )
        title.grid(row=0, column=0, columnspan=2, pady=(15, 10), padx=20)

        subtitle = tk.Label(
            self.root,
            text=f"Model: {DEFAULT_MODEL_NAME.replace('_', ' ').title()}"
            + (" (not found)" if self.model_load_error else ""),
            font=("Segoe UI", 9),
            bg=BG_COLOR,
            fg="#555",
        )
        subtitle.grid(row=1, column=0, columnspan=2, pady=(0, 10))

        form_frame = tk.Frame(self.root, bg=BG_COLOR)
        form_frame.grid(row=2, column=0, columnspan=2, padx=20)

        for i, feature in enumerate(FEATURE_COLUMNS):
            label = tk.Label(form_frame, text=feature + ":", bg=BG_COLOR, anchor="w", width=18)
            label.grid(row=i, column=0, sticky="w", pady=3)
            entry = ttk.Entry(form_frame, width=22)
            entry.grid(row=i, column=1, pady=3)
            self.entries[feature] = entry

        button_frame = tk.Frame(self.root, bg=BG_COLOR)
        button_frame.grid(row=3, column=0, columnspan=2, pady=15)

        predict_button = tk.Button(
            button_frame,
            text="Predict Water Potability",
            command=self.on_predict,
            bg=ACCENT_COLOR,
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=10,
            pady=5,
        )
        predict_button.grid(row=0, column=0)

        self.result_label = tk.Label(
            self.root,
            text="",
            font=("Segoe UI", 13, "bold"),
            bg=BG_COLOR,
            pady=10,
        )
        self.result_label.grid(row=4, column=0, columnspan=2)

    def on_predict(self):
        if self.model is None:
            messagebox.showerror(
                "Model not found",
                "Trained model file not found. Run `python src/train_models.py` first.",
            )
            return

        values = {feature: self.entries[feature].get() for feature in FEATURE_COLUMNS}
        errors = validate_inputs(values)
        if errors:
            messagebox.showerror("Invalid input", "\n".join(errors))
            self.result_label.config(text="")
            return

        try:
            result = predict_potability(values, model=self.model)
        except Exception as e:  # defensive: never let the app crash on predict
            messagebox.showerror("Prediction error", str(e))
            return

        if result == "Potable":
            self.result_label.config(text="Potable Water", fg="#1a7a33")
        else:
            self.result_label.config(text="Not Potable Water", fg="#b52020")


def main():
    root = tk.Tk()
    WaterPotabilityApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
