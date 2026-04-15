"""
ml_models.py  –  Four ML classifiers for Phase 2 sentiment analysis.

Models (all trained on TF-IDF features):
  1. Logistic Regression   – strong linear baseline, fast, interpretable
  2. SVM (LinearSVC)       – effective on high-dim sparse TF-IDF, good margin
  3. Naive Bayes (Multinomial) – probabilistic, efficient, solid on text
  4. MLP                   – neural baseline; two hidden layers

We use class_weight='balanced' where supported to handle the class imbalance
between positive (~78 %), neutral (~14 %), negative (~8 %) in Appliances.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV
import joblib
from pathlib import Path


def get_logistic_regression(random_state: int = 42) -> LogisticRegression:
    """
    Logistic Regression with L2 regularisation.
    C=1.0 is default; we tune via grid search in run_phase2.py.
    multi_class='multinomial' with 'lbfgs' handles 3-class directly.
    """
    return LogisticRegression(
        C=1.0,
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=random_state,
    )


def get_svm(random_state: int = 42):
    """
    LinearSVC wrapped in CalibratedClassifierCV so we get probability estimates.
    LinearSVC is faster than SVC(kernel='rbf') on sparse TF-IDF matrices.
    """
    base = LinearSVC(
        C=1.0,
        max_iter=5000,
        class_weight="balanced",
        random_state=random_state,
    )
    # Platt scaling for probability calibration
    return CalibratedClassifierCV(base, cv=3, method="sigmoid")


def get_naive_bayes(alpha: float = 0.1) -> MultinomialNB:
    """
    Multinomial Naive Bayes.  Works with non-negative TF-IDF (sublinear_tf
    produces values in [0, log(max_tf)+1] which are non-negative).
    alpha is the Laplace smoothing parameter.
    Note: does NOT support class_weight; we rely on balanced resampling at
    training time (train set is oversampled in run_phase2.py).
    """
    return MultinomialNB(alpha=alpha)


def get_mlp(random_state: int = 42) -> MLPClassifier:
    """
    Multi-Layer Perceptron with two hidden layers.
    relu activations, adam optimiser, early stopping on validation loss.
    """
    return MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        solver="adam",
        alpha=1e-4,           # L2 regularisation
        batch_size=64,
        learning_rate_init=1e-3,
        max_iter=100,
        early_stopping=False,
        random_state=random_state,
    )


def save_model(model, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path):
    return joblib.load(path)
