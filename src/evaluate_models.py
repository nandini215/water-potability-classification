"""
evaluate_models.py
-------------------
Evaluates every trained model on the held-out test set and produces:
  - results/model_comparison.csv        (accuracy, precision, recall, F1)
  - results/figures/*.png               (EDA + evaluation plots)

Every number in model_comparison.csv is computed directly from the
actual trained models on the actual test split -- nothing here is
hand-entered.
"""

import joblib
import matplotlib

matplotlib.use("Agg")  # headless-safe backend for script/CI use
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from preprocessing import BASE_DIR, FEATURE_COLUMNS, TARGET_COLUMN, load_data, prepare_data
from train_models import MODELS_DIR

RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

MODEL_DISPLAY_NAMES = {
    "random_forest": "Random Forest",
    "naive_bayes": "Naive Bayes",
    "knn": "KNN",
    "lvq": "LVQ",
    "adaboost": "AdaBoost",
}


def load_trained_models(models_dir=MODELS_DIR) -> dict:
    models = {}
    for name in MODEL_DISPLAY_NAMES:
        path = models_dir / f"{name}.joblib"
        if path.exists():
            models[name] = joblib.load(path)
    return models


def evaluate(models: dict, X_test, y_test) -> pd.DataFrame:
    rows = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        rows.append(
            {
                "Model": MODEL_DISPLAY_NAMES[name],
                "Accuracy": round(accuracy_score(y_test, y_pred), 4),
                "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
                "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
                "F1 Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("F1 Score", ascending=False).reset_index(drop=True)


def save_classification_reports(models: dict, X_test, y_test, out_dir=RESULTS_DIR):
    report_path = out_dir / "classification_reports.txt"
    with open(report_path, "w") as f:
        for name, model in models.items():
            y_pred = model.predict(X_test)
            f.write(f"=== {MODEL_DISPLAY_NAMES[name]} ===\n")
            f.write(classification_report(y_test, y_pred, target_names=["Not Potable", "Potable"]))
            f.write("\n\n")
    print(f"Saved classification reports -> {report_path}")


def plot_class_distribution(df: pd.DataFrame, out_dir=FIGURES_DIR):
    plt.figure(figsize=(5, 4))
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    sns.barplot(x=["Not Potable (0)", "Potable (1)"], y=counts.values, hue=["Not Potable (0)", "Potable (1)"], legend=False, palette="Blues_d")
    plt.title("Target Class Distribution")
    plt.ylabel("Number of Samples")
    for i, v in enumerate(counts.values):
        plt.text(i, v + 20, str(v), ha="center")
    plt.tight_layout()
    plt.savefig(out_dir / "class_distribution.png", dpi=150)
    plt.close()


def plot_feature_distributions(df: pd.DataFrame, out_dir=FIGURES_DIR):
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    for ax, col in zip(axes.flatten(), FEATURE_COLUMNS):
        sns.histplot(df[col].dropna(), kde=True, ax=ax, color="steelblue")
        ax.set_title(col)
    plt.suptitle("Feature Distributions", y=1.02, fontsize=14)
    plt.tight_layout()
    plt.savefig(out_dir / "feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame, out_dir=FIGURES_DIR):
    plt.figure(figsize=(9, 7))
    corr = df[FEATURE_COLUMNS + [TARGET_COLUMN]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(out_dir / "correlation_heatmap.png", dpi=150)
    plt.close()


def plot_boxplots(df: pd.DataFrame, out_dir=FIGURES_DIR):
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    for ax, col in zip(axes.flatten(), FEATURE_COLUMNS):
        sns.boxplot(x=TARGET_COLUMN, y=col, hue=TARGET_COLUMN, data=df, ax=ax, palette="Set2", legend=False)
        ax.set_title(col)
        ax.set_xlabel("Potability")
    plt.suptitle("Feature Boxplots by Potability", y=1.02, fontsize=14)
    plt.tight_layout()
    plt.savefig(out_dir / "boxplots_by_target.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_model_comparison(results_df: pd.DataFrame, out_dir=FIGURES_DIR):
    melted = results_df.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1 Score"],
                              var_name="Metric", value_name="Score")
    plt.figure(figsize=(10, 6))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric")
    plt.title("Model Comparison Across Metrics")
    plt.ylim(0, 1)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison.png", dpi=150)
    plt.close()


def plot_confusion_matrix_for_best(models: dict, results_df: pd.DataFrame, X_test, y_test, out_dir=FIGURES_DIR):
    best_display_name = results_df.iloc[0]["Model"]
    best_key = [k for k, v in MODEL_DISPLAY_NAMES.items() if v == best_display_name][0]
    best_model = models[best_key]
    y_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Not Potable", "Potable"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix - {best_display_name} (Best Model)")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix_best_model.png", dpi=150)
    plt.close()
    return best_display_name


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    X_train, X_test, y_train, y_test, _ = prepare_data()
    models = load_trained_models()

    if not models:
        raise RuntimeError("No trained models found. Run train_models.py first.")

    results_df = evaluate(models, X_test, y_test)
    results_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    print("\nModel Comparison (real results on held-out test set):\n")
    print(results_df.to_string(index=False))

    save_classification_reports(models, X_test, y_test)

    plot_class_distribution(df)
    plot_feature_distributions(df)
    plot_correlation_heatmap(df)
    plot_boxplots(df)
    plot_model_comparison(results_df)
    best_name = plot_confusion_matrix_for_best(models, results_df, X_test, y_test)

    print(f"\nBest model by F1 score: {best_name}")
    print(f"Figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
