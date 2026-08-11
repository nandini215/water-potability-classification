# Water Potability Classification

A machine learning project that classifies water samples as **potable**
(safe to drink) or **not potable** based on 9 water-quality measurements,
comparing 5 classification algorithms and shipping both a desktop app and
a live web demo for interactive predictions.

## Live Demo

[Live Demo](https://water-potability-classification-pflreb3oxwzw3ykbxnmk4k.streamlit.app/)

A Streamlit web interface for the existing trained Random Forest model —
enter the 9 water-quality parameters and get an instant Potable / Not
Potable prediction in the browser, no installation required. It's a thin
UI layer on top of the same `src/predict.py` logic used by the Tkinter
app below; the model itself is not retrained or changed in any way for
the web version.

## Overview

Access to safe drinking water is something water-quality labs monitor
using chemical/physical measurements rather than manual inspection. This
project explores whether a set of 9 standard water-quality parameters
(pH, hardness, dissolved solids, etc.) can predict whether a water sample
is potable, using supervised machine learning.

The project covers the full pipeline: data loading, missing-value
handling, exploratory data analysis, training and comparing 5
classifiers, and a Tkinter desktop app for entering new measurements and
getting a live prediction.

## Problem Statement

Given 9 measured water-quality parameters for a sample, predict whether
that sample is **potable (1)** or **not potable (0)**. This is a binary
classification problem on tabular, numeric data.

## Dataset

- **Source:** [Water Potability dataset, Kaggle](https://www.kaggle.com/datasets/adityakadiwal/water-potability)
- **Size:** 3,276 samples, 9 features, 1 binary target
- **Class balance:** 1,998 Not Potable (61%) / 1,278 Potable (39%) — mildly imbalanced, not severe enough to require resampling
- **Missing values:** `Sulfate` (23.8%), `ph` (15.0%), `Trihalomethanes` (5.0%); all other columns are complete

## Features Used

| Feature | Description |
|---|---|
| `ph` | Acidity/alkalinity of the water (0–14 scale) |
| `Hardness` | Capacity of water to precipitate soap, caused by calcium/magnesium |
| `Solids` | Total dissolved solids (mg/L) |
| `Chloramines` | Disinfectant concentration (mg/L) |
| `Sulfate` | Sulfate concentration (mg/L) |
| `Conductivity` | Electrical conductivity of the water |
| `Organic_carbon` | Total organic carbon (mg/L) |
| `Trihalomethanes` | Disinfection byproduct concentration (µg/L) |
| `Turbidity` | Cloudiness of the water (NTU) |

**Target:** `Potability` (0 = Not Potable, 1 = Potable)

## Machine Learning Models

Five classifiers are trained and compared, consistent with the original
project:

- **Random Forest**
- **Naive Bayes** (GaussianNB)
- **K-Nearest Neighbors (KNN)**
- **LVQ** (Learning Vector Quantization)
- **AdaBoost**

> **Note on LVQ:** scikit-learn has no built-in LVQ implementation, and
> the only maintained third-party option on PyPI (`sklearn-lvq`) fails
> against the current scipy version. Rather than depend on an
> unmaintained, broken package, LVQ is implemented directly in
> `src/lvq.py` — a small, dependency-free LVQ1 classifier.

## Data Preprocessing

1. **Load** the CSV (`src/preprocessing.py`, resolved via a relative
   path, no hardcoded local paths).
2. **Stratified train/test split** (80/20, `random_state=42`) — done
   **before** any imputation.
3. **Missing-value imputation**: fill with the mean, computed on the
   **training split only**, then apply that same mean to the test set.
4. **Feature scaling**: applied only for the two distance-based models
   (KNN, LVQ) via a `StandardScaler` fit on the training data, inside a
   scikit-learn `Pipeline`. Random Forest, Naive Bayes, and AdaBoost use
   unscaled features.

**What changed vs. the original notebook, and why:** the original
notebook computed `df.fillna(df.mean())` on the *entire* dataset before
splitting, which leaks test-set statistics into training. It also never
scaled features for KNN. Both are fixed here to produce a methodologically
sound, leakage-free pipeline — this is the main technical improvement
over the original version, not a change in approach or models used.

## Exploratory Data Analysis

The notebook includes:
- Target class distribution (mild imbalance, ~61/39)
- Per-feature distribution histograms
- A correlation heatmap between all 9 features and the target
- Boxplots of each feature split by potability

None of the individual features show a strong linear correlation with
`Potability` — this is consistent with the modest classification
performance below, and suggests the classes aren't easily separable
with these 9 features alone.

## Model Evaluation

All metrics below are computed directly from the trained models on the
held-out 20% test set (656 samples) — **these are the actual results
from running this codebase, not estimates.**

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Random Forest | 0.6585 | 0.6333 | 0.2969 | **0.4043** |
| KNN | 0.6143 | 0.5092 | 0.3242 | 0.3962 |
| LVQ | 0.6738 | 0.7333 | 0.2578 | 0.3815 |
| Naive Bayes | 0.6113 | 0.5054 | 0.1836 | 0.2693 |
| AdaBoost | 0.6189 | 0.6000 | 0.0703 | 0.1259 |

(Regenerate this table anytime with `python src/evaluate_models.py`; it's
also saved to `results/model_comparison.csv`.)

**What these numbers mean:** every model struggles to catch the
"Potable" class specifically — recall for that class ranges from 0.07
(AdaBoost) to 0.32 (KNN). Accuracy alone (0.61–0.67 across models) looks
reasonable at first glance, but it's not much better than the ~61%
you'd get by always predicting "Not Potable." **F1-score** is used as
the primary comparison metric here because it balances precision and
recall and doesn't reward a model for just favoring the majority class.

This is an honest limitation, not a bug: it's consistent with widely
reported results on this same Kaggle dataset, where the 9 physicochemical
features have a fairly weak relationship with potability. See "Future
Enhancements" below for realistic next steps.

## Best Model

**Random Forest** — highest F1-score (0.4043) among the 5 models. LVQ has
higher precision and accuracy, but noticeably lower recall than Random
Forest; AdaBoost has the highest precision-recall imbalance (barely
predicts the minority class at all). Random Forest is used as the
default model in `src/predict.py` and the Tkinter app.

## Prediction Applications

Two interfaces are provided for the same underlying model. Neither
retrains anything — both load `models/random_forest.joblib` and share
the exact same validation/prediction code in `src/predict.py`.

### Desktop app (Tkinter)

`app/app.py`:
1. Enter the 9 water-quality parameters.
2. Click **Predict Water Potability**.
3. The app loads the already-trained Random Forest model (`models/random_forest.joblib`) — it does **not** retrain — applies the same imputation/preprocessing used at training time, and displays **"Potable Water"** or **"Not Potable Water"**.

**Changes from the original app:**
- Removed a hardcoded Windows background-image path that crashed the app
  on any machine other than the original author's.
- Added real input validation: empty fields, non-numeric values,
  negative values, and values outside a realistic range are caught with
  a clear error message instead of crashing the app.
- Fixed a label-mapping bug: the original code predicted `0` → "Potable",
  but in this dataset `Potability == 1` is the potable class. This is
  corrected.

### Web app (Streamlit)

`app/streamlit_app.py` is a browser-based version of the same
prediction tool, suitable for sharing a live link with recruiters
without asking them to install anything:
1. Enter the 9 water-quality parameters (fields are pre-filled with the
   actual training-set averages from `models/train_means.joblib` as a
   convenient, real starting point — not invented sample data).
2. Click **Predict**.
3. It imports and calls the same `load_model`, `validate_inputs`, and
   `predict_potability` functions from `src/predict.py` as the Tkinter
   app — the prediction logic, feature order, and preprocessing are
   identical, just presented through a web UI instead of Tkinter.

See [Running the Streamlit App Locally](#running-the-streamlit-app-locally)
below, and [Deploying to Streamlit Community Cloud](#deploying-to-streamlit-community-cloud)
to get the public URL.

## Project Structure

```
water-potability-classification/
│
├── data/
│   └── water_potability.csv
│
├── notebooks/
│   └── water_potability_analysis.ipynb
│
├── src/
│   ├── preprocessing.py       # loading, imputation, train/test split
│   ├── train_models.py        # trains and saves all 5 models
│   ├── evaluate_models.py     # metrics + all plots
│   ├── predict.py             # load model + validate + predict (no retraining)
│   └── lvq.py                 # custom dependency-free LVQ1 implementation
│
├── app/
│   ├── app.py                 # Tkinter prediction interface
│   └── streamlit_app.py       # Streamlit web prediction interface
│
├── models/
│   ├── README.md
│   └── *.joblib                # trained model artifacts
│
├── results/
│   ├── model_comparison.csv
│   ├── classification_reports.txt
│   └── figures/                # EDA + evaluation plots
│
├── requirements.txt
├── .gitignore
├── README.md
└── LICENSE
```

## Technologies Used

- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- Tkinter
- Streamlit
- Jupyter Notebook
- Joblib (model persistence)

## Installation

```bash
git clone https://github.com/<your-username>/water-potability-classification.git
cd water-potability-classification
pip install -r requirements.txt
```

> Tkinter is part of the Python standard library on Windows/macOS. On
> Linux, install it separately if needed: `sudo apt-get install python3-tk`.

## Running the Project

**1. Explore the analysis / retrain models via notebook:**
```bash
jupyter notebook notebooks/water_potability_analysis.ipynb
```

**2. Or retrain models via script:**
```bash
cd src
python train_models.py       # trains and saves all 5 models to models/
python evaluate_models.py    # generates results/model_comparison.csv and all plots
```

**3. Run the desktop prediction app** (uses the already-saved model, no retraining):
```bash
python app/app.py
```

**4. Run the web prediction app locally** (same model, no retraining):
```bash
streamlit run app/streamlit_app.py
```
This opens the app in your browser, by default at `http://localhost:8501`.

### Running the Streamlit App Locally

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Requirements:
- `models/random_forest.joblib` and `models/train_means.joblib` must
  exist (they're already committed to this repo — see
  `models/README.md` — or regenerate them with `python src/train_models.py`).
- No additional configuration or environment variables are needed; all
  paths are resolved relative to the project root, so this works the
  same on Windows, macOS, and Linux.

### Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (see Git commands below) with
   `app/streamlit_app.py`, `requirements.txt`, and the `models/*.joblib`
   files all committed.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in
   with your GitHub account.
3. Click **New app**, then select this repository and the branch you
   pushed to (typically `main`).
4. Set **Main file path** to:
   ```
   app/streamlit_app.py
   ```
5. Click **Deploy**. Streamlit Community Cloud installs everything from
   `requirements.txt` automatically and starts the app.
6. Once the build finishes, Streamlit assigns a public URL in the form
   `https://<your-app-name>.streamlit.app` — that is your live demo
   link. Copy it and replace `ADD_STREAMLIT_URL_HERE` in the
   [Live Demo](#live-demo) section above with that URL.
7. Any future `git push` to the deployed branch automatically redeploys
   the app.

## Results

See [Model Evaluation](#model-evaluation) above for the full comparison
table, and `results/figures/` for:
- `class_distribution.png`
- `feature_distributions.png`
- `correlation_heatmap.png`
- `boxplots_by_target.png`
- `model_comparison.png`
- `confusion_matrix_best_model.png`

Full per-model classification reports (precision/recall/F1 per class)
are in `results/classification_reports.txt`.

## Future Enhancements

Realistic next steps, not yet implemented:

- **Hyperparameter tuning** (GridSearchCV/RandomizedSearchCV) for each
  model — none of the 5 models here use tuned hyperparameters.
- **REST API** — wrap `predict.py` in a Flask/FastAPI endpoint so other
  services (not just the Tkinter/Streamlit UIs) could call the model
  programmatically.
- **Additional features or data sources** — the current 9 features have
  a weak relationship with potability; richer water-quality data could
  meaningfully improve recall on the "Potable" class.
- **Model monitoring** — track prediction drift if this were used with
  live incoming data.

## Interview Preparation

<details>
<summary><b>Why did you choose this project?</b></summary>

Water quality is a real, understandable public-health problem, and the
dataset is a clean binary classification task that let me practice the
full ML workflow — cleaning, EDA, comparing multiple algorithms, and
shipping a usable prediction interface, not just a notebook.
</details>

<details>
<summary><b>What is water potability?</b></summary>

Potability means the water is safe for human consumption based on
chemical and physical quality standards.
</details>

<details>
<summary><b>What dataset did you use?</b></summary>

The Water Potability dataset from Kaggle — 3,276 samples with 9
water-quality measurements and a binary `Potability` label.
</details>

<details>
<summary><b>What are the input features?</b></summary>

pH, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic
Carbon, Trihalomethanes, and Turbidity.
</details>

<details>
<summary><b>What is the target variable?</b></summary>

`Potability` — 1 if the water is potable, 0 if it is not.
</details>

<details>
<summary><b>How did you handle missing values?</b></summary>

Three columns had missing values (Sulfate, ph, Trihalomethanes). I filled
them with the mean, computed only from the training split, then applied
that same mean to the test split — so no information from the test set
leaks into training.
</details>

<details>
<summary><b>Why did you use KNN?</b></summary>

KNN is a simple, interpretable baseline that classifies a sample based
on the majority class of its nearest neighbors in feature space. It's
useful as a comparison point against more complex models like Random
Forest.
</details>

<details>
<summary><b>Why did you use Random Forest?</b></summary>

Random Forest is an ensemble of decision trees that can capture
non-linear relationships and feature interactions without much tuning,
which made it a strong candidate given that no single feature correlates
strongly with potability on its own.
</details>

<details>
<summary><b>Why compare multiple models?</b></summary>

Different algorithms make different assumptions (e.g. Naive Bayes
assumes feature independence; KNN relies on distance; Random Forest
doesn't assume linearity). Comparing several on the same test set is the
only reliable way to find which approach actually fits this data best,
rather than guessing.
</details>

<details>
<summary><b>What is overfitting?</b></summary>

When a model learns the training data too closely — including its noise
— so it performs well on training data but poorly on new, unseen data.
</details>

<details>
<summary><b>What is underfitting?</b></summary>

When a model is too simple to capture the real patterns in the data, so
it performs poorly on both training and test data.
</details>

<details>
<summary><b>What is train-test split?</b></summary>

Splitting the dataset into a portion used to train the model (80% here)
and a portion held out to evaluate it (20% here), so performance is
measured on data the model never saw during training.
</details>

<details>
<summary><b>What is feature scaling?</b></summary>

Transforming features onto a comparable numeric range (e.g. mean 0,
standard deviation 1 with `StandardScaler`). It matters for
distance-based algorithms like KNN and LVQ, where a feature with a much
larger numeric range would otherwise dominate the distance calculation.
</details>

<details>
<summary><b>What is accuracy?</b></summary>

The proportion of all predictions that were correct.
</details>

<details>
<summary><b>What is precision?</b></summary>

Of all the samples the model predicted as "Potable," the proportion that
were actually potable.
</details>

<details>
<summary><b>What is recall?</b></summary>

Of all the samples that were actually "Potable," the proportion the
model correctly identified.
</details>

<details>
<summary><b>What is F1-score?</b></summary>

The harmonic mean of precision and recall — a single number that
balances both, useful when you care about both false positives and
false negatives, especially with an imbalanced target.
</details>

<details>
<summary><b>What is a confusion matrix?</b></summary>

A table showing counts of true positives, true negatives, false
positives, and false negatives — it shows exactly what kind of mistakes
a model is making, not just an overall score.
</details>

<details>
<summary><b>Which model performed best?</b></summary>

Random Forest, by F1-score (0.4043), though the margin over KNN (0.3962)
and LVQ (0.3815) is fairly small — see the Model Evaluation table above.
</details>

<details>
<summary><b>Why did you select the final model?</b></summary>

I compared all 5 models on the same held-out test set and chose based on
F1-score rather than accuracy, since accuracy is misleading here (the
majority "Not Potable" class makes even a lazy classifier look
accuracy-decent).
</details>

<details>
<summary><b>How does the Tkinter application work?</b></summary>

It loads the already-trained model file (`.joblib`) at startup, collects
9 numeric inputs from the user, validates them, applies the same
preprocessing used during training, and calls `.predict()` on the saved
model to display the result — it never retrains anything.
</details>

<details>
<summary><b>How does the saved model work?</b></summary>

`train_models.py` fits each model once and saves it to disk with
`joblib.dump()`. `predict.py` and the app load that file with
`joblib.load()` and call `.predict()` directly, so prediction is fast and
consistent instead of retraining on every use.
</details>

<details>
<summary><b>What challenges did you face?</b></summary>

The original comparison code referenced pre-trained pickle files for
Naive Bayes/KNN/LVQ/AdaBoost whose training code wasn't included in the
notebook, so I had to reconstruct real training code for all 5 models.
I also found that the only available LVQ library on PyPI doesn't work
with the current scipy version, so I wrote a small LVQ1 implementation
from scratch instead of leaving LVQ out.
</details>

<details>
<summary><b>What would you improve in the future?</b></summary>

Hyperparameter tuning for each model, and exploring whether recall on
the "Potable" class specifically can be improved — see Future
Enhancements above.
</details>

<details>
<summary><b>How does the Streamlit web app relate to the Tkinter app?</b></summary>

They're two front ends for the same trained model. `app/streamlit_app.py`
imports the same `load_model`, `validate_inputs`, and `predict_potability`
functions from `src/predict.py` that `app/app.py` uses, so there's one
source of truth for preprocessing, feature order, and prediction logic —
the web app doesn't retrain or duplicate any of it, it just presents it
in a browser so it can be shared as a public link.
</details>

## Screenshots

Not included in this repo (no fake screenshots). After running the
project locally, capture and add these to make the README more visual
for recruiters:

1. **EDA visualization** — e.g. `results/figures/correlation_heatmap.png` or `feature_distributions.png`
2. **Model comparison chart** — `results/figures/model_comparison.png`
3. **Confusion matrix** — `results/figures/confusion_matrix_best_model.png`
4. **Tkinter prediction interface** — a screenshot of `app/app.py` running, empty form
5. **Prediction result** — a screenshot of the app after clicking "Predict Water Potability," showing the result label

## Resume Description

**Water Potability Classification – Machine Learning Project**
*Technologies: Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Tkinter*

- Built an end-to-end binary classification pipeline predicting water
  potability from 9 water-quality features, including a leakage-free
  preprocessing pipeline (train-only imputation, correct feature scaling
  for distance-based models).
- Trained and compared 5 classification algorithms (Random Forest, Naive
  Bayes, KNN, LVQ, AdaBoost), selecting the best model by F1-score on a
  held-out test set rather than accuracy alone.
- Implemented a dependency-free LVQ1 classifier from scratch after
  identifying that the only available third-party LVQ library was
  broken against the current scipy version.
- Built a Tkinter desktop application that loads the trained model and
  serves real-time predictions with input validation, without retraining
  on each use.

## License

MIT — see [LICENSE](LICENSE).
