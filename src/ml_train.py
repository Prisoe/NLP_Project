"""
ml_train.py  –  Training helpers for Phase 2 ML models.

Provides:
  - train_model()        : fit any sklearn estimator on sparse X
  - grid_search_model()  : simple param grid search over val set
  - training_report()    : returns dict with training metrics + best params
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from typing import Any

LABELS = ["negative", "neutral", "positive"]


# ---------------------------------------------------------------------------
# Core training
# ---------------------------------------------------------------------------

def train_model(model, X_train, y_train):
    """Fit and return the model."""
    model.fit(X_train, y_train)
    return model


def predict(model, X):
    """Predict, converting sparse to dense if model is MLP."""
    from sklearn.neural_network import MLPClassifier
    from scipy.sparse import issparse
    if isinstance(model, MLPClassifier) and issparse(X):
        X = X.toarray()
    return model.predict(X)


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def full_metrics(y_true, y_pred, labels=LABELS) -> dict:
    acc = accuracy_score(y_true, y_pred)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    return {
        "accuracy": round(float(acc), 4),
        "precision_macro": round(float(p_macro), 4),
        "recall_macro": round(float(r_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "precision_weighted": round(float(p_w), 4),
        "recall_weighted": round(float(r_w), 4),
        "f1_weighted": round(float(f1_w), 4),
    }


def confusion_df(y_true, y_pred, labels=LABELS) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(
        cm,
        index=[f"true_{l}" for l in labels],
        columns=[f"pred_{l}" for l in labels],
    )


def per_class_df(y_true, y_pred, labels=LABELS) -> pd.DataFrame:
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return pd.DataFrame({
        "class": labels,
        "precision": [round(x, 4) for x in p],
        "recall": [round(x, 4) for x in r],
        "f1": [round(x, 4) for x in f1],
        "support": list(sup),
    })


# ---------------------------------------------------------------------------
# Grid search helpers (manual, over val set — avoids nested cross-val cost)
# ---------------------------------------------------------------------------

def _clone_with_params(model_factory, params: dict):
    """Return a fresh model with updated params."""
    m = model_factory()
    m.set_params(**params)
    return m


def grid_search_lr(X_tr, y_tr, X_val, y_val):
    """Grid search C for Logistic Regression."""
    from .ml_models import get_logistic_regression
    best_f1, best_c, best_model = -1, 1.0, None
    for c in [0.01, 0.1, 1.0, 5.0, 10.0]:
        m = get_logistic_regression()
        m.set_params(C=c)
        m.fit(X_tr, y_tr)
        preds = m.predict(X_val)
        _, _, f1, _ = precision_recall_fscore_support(
            y_val, preds, labels=LABELS, average="macro", zero_division=0
        )
        if f1 > best_f1:
            best_f1, best_c, best_model = f1, c, m
    return best_model, {"C": best_c, "val_macro_f1": round(best_f1, 4)}


def grid_search_svm(X_tr, y_tr, X_val, y_val):
    """Grid search C for SVM."""
    from sklearn.svm import LinearSVC
    from sklearn.calibration import CalibratedClassifierCV
    best_f1, best_c, best_model = -1, 1.0, None
    for c in [0.01, 0.1, 1.0, 5.0]:
        base = LinearSVC(C=c, max_iter=2000, class_weight="balanced", random_state=42)
        m = CalibratedClassifierCV(base, cv=3, method="sigmoid")
        m.fit(X_tr, y_tr)
        preds = m.predict(X_val)
        _, _, f1, _ = precision_recall_fscore_support(
            y_val, preds, labels=LABELS, average="macro", zero_division=0
        )
        if f1 > best_f1:
            best_f1, best_c, best_model = f1, c, m
    return best_model, {"C": best_c, "val_macro_f1": round(best_f1, 4)}


def grid_search_nb(X_tr, y_tr, X_val, y_val):
    """Grid search alpha for Naive Bayes."""
    from .ml_models import get_naive_bayes
    best_f1, best_a, best_model = -1, 0.1, None
    for a in [0.01, 0.05, 0.1, 0.5, 1.0]:
        m = MultinomialNB(alpha=a)
        m.fit(X_tr, y_tr)
        preds = m.predict(X_val)
        _, _, f1, _ = precision_recall_fscore_support(
            y_val, preds, labels=LABELS, average="macro", zero_division=0
        )
        if f1 > best_f1:
            best_f1, best_a, best_model = f1, a, m
    return best_model, {"alpha": best_a, "val_macro_f1": round(best_f1, 4)}


def grid_search_mlp(X_tr, y_tr, X_val, y_val):
    """Grid search hidden size for MLP. Converts sparse to dense."""
    from .ml_models import get_mlp
    from scipy.sparse import issparse
    X_tr_d  = X_tr.toarray()  if issparse(X_tr)  else X_tr
    X_val_d = X_val.toarray() if issparse(X_val) else X_val
    best_f1, best_hl, best_model = -1, (256, 128), None
    for hl in [(128, 64), (256, 128)]:
        m = get_mlp()
        m.set_params(hidden_layer_sizes=hl)
        m.fit(X_tr_d, y_tr)
        preds = m.predict(X_val_d)
        _, _, f1, _ = precision_recall_fscore_support(
            y_val, preds, labels=LABELS, average="macro", zero_division=0
        )
        if f1 > best_f1:
            best_f1, best_hl, best_model = f1, hl, m
    return best_model, {"hidden_layer_sizes": str(best_hl), "val_macro_f1": round(best_f1, 4)}
