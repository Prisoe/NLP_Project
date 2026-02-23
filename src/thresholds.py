import numpy as np
from sklearn.metrics import f1_score, recall_score

LABELS = ["negative", "neutral", "positive"]

def best_thresholds(
    scores,
    y_true,
    min_gap=0.10,
    min_per_class=1,
    objective="macro_f1",
    class_weights=None
):
    """
    Constrained threshold search with selectable objective.

    Threshold constraints:
      - neg_t in [-0.6, 0.0]
      - pos_t in [0.0, 0.6]
      - pos_t - neg_t >= min_gap

    No-collapse constraint:
      - predicted counts for each class >= min_per_class

    objective:
      - "macro_f1": macro F1
      - "macro_recall": macro recall
      - "weighted_fn_f1": weighted F1 where negative/neutral can be weighted more

    class_weights:
      - used only for "weighted_fn_f1"
      - dict like {"negative": 0.45, "neutral": 0.45, "positive": 0.10}
    """
    if class_weights is None:
        class_weights = {"negative": 0.45, "neutral": 0.45, "positive": 0.10}

    best = None
    best_score = -1.0

    neg_grid = np.arange(-0.6, 0.01, 0.02)
    pos_grid = np.arange(0.0, 0.61, 0.02)

    for neg_t in neg_grid:
        for pos_t in pos_grid:
            if (pos_t - neg_t) < min_gap:
                continue

            y_pred = []
            for s in scores:
                if s <= neg_t:
                    y_pred.append("negative")
                elif s >= pos_t:
                    y_pred.append("positive")
                else:
                    y_pred.append("neutral")

            # no-collapse
            if min_per_class > 0:
                if (y_pred.count("negative") < min_per_class or
                    y_pred.count("neutral")  < min_per_class or
                    y_pred.count("positive") < min_per_class):
                    continue

            # pick objective
            if objective == "macro_f1":
                score = f1_score(y_true, y_pred, average="macro", zero_division=0)

            elif objective == "macro_recall":
                score = recall_score(y_true, y_pred, average="macro", zero_division=0)

            elif objective == "weighted_fn_f1":
                # per-class F1, then weighted sum
                f1_per = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
                f1_map = dict(zip(LABELS, f1_per))
                score = (
                    class_weights["negative"] * f1_map["negative"] +
                    class_weights["neutral"]  * f1_map["neutral"] +
                    class_weights["positive"] * f1_map["positive"]
                )
            else:
                raise ValueError("objective must be one of: macro_f1, macro_recall, weighted_fn_f1")

            if score > best_score:
                best_score = float(score)
                best = (float(neg_t), float(pos_t))

    return best, best_score
