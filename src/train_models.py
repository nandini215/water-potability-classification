"""
train_models.py
----------------
Trains the five classification models used in the original project
(Random Forest, Naive Bayes, KNN, LVQ, AdaBoost) on the water
potability dataset and saves each trained model to models/.

Enhancement over the original notebook:
KNN and LVQ are distance-based algorithms, so both are trained inside
a scikit-learn Pipeline with StandardScaler (fit on the training data
only). The original notebook did not scale features at all, which
particularly disadvantages KNN. Random Forest, Naive Bayes and
AdaBoost do not require scaling and are trained on the raw
(imputed) features, matching the original approach.

Note on LVQ:
scikit-learn has no built-in LVQ implementation. The original
notebook loaded a pre-trained `lvq_model.pkl` whose training code was
not present in the notebook. The only maintained third-party option
on PyPI (`sklearn-lvq`) fails against the current scipy version, so
LVQ is implemented directly in `lvq.py` (a small, dependency-free
LVQ1 implementation) instead of relying on a broken package.
"""

import time
from pathlib import Path

import joblib
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lvq import LVQ1Classifier
from preprocessing import BASE_DIR, prepare_data

MODELS_DIR = BASE_DIR / "models"


def build_models(random_state: int = 42) -> dict:
    """Return a dict of {model_name: unfitted estimator/pipeline}."""
    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=100, random_state=random_state
        ),
        "naive_bayes": GaussianNB(),
        "knn": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "adaboost": AdaBoostClassifier(n_estimators=100, random_state=random_state),
        "lvq": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LVQ1Classifier(
                        prototypes_per_class=15,
                        learning_rate=0.3,
                        epochs=30,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }

    return models


def train_all_models(X_train, y_train, random_state: int = 42) -> dict:
    """Fit every model on the training data. Returns {name: fitted_model}."""
    models = build_models(random_state=random_state)
    fitted = {}
    for name, model in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start
        print(f"Trained {name} in {elapsed:.2f}s")
        fitted[name] = model
    return fitted


def save_models(fitted_models: dict, out_dir: Path = MODELS_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, model in fitted_models.items():
        path = out_dir / f"{name}.joblib"
        joblib.dump(model, path)
        print(f"Saved {name} -> {path}")


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, train_means = prepare_data()
    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

    fitted_models = train_all_models(X_train, y_train)
    save_models(fitted_models)

    # Persist the imputation means alongside the models so predict.py
    # can apply the exact same preprocessing used during training.
    joblib.dump(train_means, MODELS_DIR / "train_means.joblib")
    print(f"Saved train_means -> {MODELS_DIR / 'train_means.joblib'}")
