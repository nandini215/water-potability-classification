"""
lvq.py
------
A small, dependency-free implementation of LVQ1 (Learning Vector
Quantization), written as a scikit-learn-compatible estimator.

Why a custom implementation instead of a library:
The only maintained third-party LVQ package available on PyPI
(`sklearn-lvq`) fails to run with the current scipy version
(`ValueError: 'x0' must only have one dimension.` inside its
optimizer). Rather than pin the whole project to an old, unmaintained
scipy just to keep a niche dependency working, LVQ1 is implemented
directly here. The algorithm is simple enough that this is a small
amount of code, and it removes an unreliable dependency from the
project.

Algorithm (LVQ1):
1. Initialize a set of labeled "prototype" vectors, drawn from the
   training data (a fixed number per class).
2. For a number of epochs, for each training sample:
   - Find the closest prototype (Euclidean distance).
   - If the prototype's class matches the sample's class, move the
     prototype TOWARD the sample.
   - Otherwise, move the prototype AWAY from the sample.
   - The learning rate decays linearly across epochs.
3. To predict, assign a new sample the class of its closest prototype.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


class LVQ1Classifier(BaseEstimator, ClassifierMixin):
    """Learning Vector Quantization (LVQ1) classifier."""

    def __init__(
        self,
        prototypes_per_class: int = 10,
        learning_rate: float = 0.3,
        epochs: int = 30,
        random_state: int = 42,
    ):
        self.prototypes_per_class = prototypes_per_class
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.random_state = random_state

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        rng = np.random.RandomState(self.random_state)

        self.classes_ = np.unique(y)
        prototypes = []
        proto_labels = []

        # Initialize prototypes by sampling real training points per class
        for cls in self.classes_:
            cls_samples = X[y == cls]
            n_take = min(self.prototypes_per_class, len(cls_samples))
            idx = rng.choice(len(cls_samples), size=n_take, replace=False)
            prototypes.append(cls_samples[idx])
            proto_labels.append(np.full(n_take, cls))

        self.prototypes_ = np.vstack(prototypes)
        self.proto_labels_ = np.concatenate(proto_labels)

        n_samples = X.shape[0]
        for epoch in range(self.epochs):
            lr = self.learning_rate * (1 - epoch / self.epochs)
            order = rng.permutation(n_samples)
            for i in order:
                sample, label = X[i], y[i]
                dists = np.linalg.norm(self.prototypes_ - sample, axis=1)
                closest = np.argmin(dists)
                direction = sample - self.prototypes_[closest]
                if self.proto_labels_[closest] == label:
                    self.prototypes_[closest] += lr * direction
                else:
                    self.prototypes_[closest] -= lr * direction

        return self

    def predict(self, X):
        check_is_fitted(self, "prototypes_")
        X = check_array(X)
        preds = np.empty(X.shape[0], dtype=self.proto_labels_.dtype)
        for i, sample in enumerate(X):
            dists = np.linalg.norm(self.prototypes_ - sample, axis=1)
            preds[i] = self.proto_labels_[np.argmin(dists)]
        return preds
