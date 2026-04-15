"""
recommender.py  –  Sentiment-enhanced collaborative filtering for Phase 2.

Approach (from the paper: "Recommender systems based on user reviews"):
  The paper highlights that raw star ratings can be noisy or misleading —
  users may click 5 stars out of habit while writing a negative review.
  The solution: enhance (adjust) the numeric rating using the sentiment
  polarity of the review text, producing a "corrected effective rating"
  that better reflects the user's true opinion.

Enhancement formula:
    effective_rating = alpha * raw_rating + (1 - alpha) * sentiment_scaled

Where:
    sentiment_scaled = (vader_compound + 1) / 2 * 5   # maps [-1,1] to [0,5]
    alpha = 0.6  (weight for original rating; sentiment fills the remaining 40%)

We then build a user-item rating matrix from effective_ratings and apply
SVD-based (Truncated SVD / matrix factorisation) collaborative filtering
to predict unseen ratings.

Pseudocode:
-----------
1. For each review r in dataset:
     vader_score    ← VADER(r.reviewText)
     sent_scaled    ← (vader_score + 1) / 2 * 5
     r.eff_rating   ← 0.6 * r.overall + 0.4 * sent_scaled

2. Build user-item matrix M where M[u, i] = eff_rating (0 if unknown)

3. Apply TruncatedSVD(k=50) to factorise M ≈ U * Σ * V^T

4. Reconstruct predicted matrix M_pred = U * Σ * V^T

5. For a target user u, recommend top-N items with highest M_pred[u, i]
   where M[u, i] == 0 (not yet rated)

6. Evaluation:
     - Compare eff_rating vs raw_rating distributions (histogram)
     - Report RMSE of reconstructed M_pred vs held-out test ratings
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# ---------------------------------------------------------------------------
# Step 1: Sentiment-enhanced rating
# ---------------------------------------------------------------------------

_ANALYZER = SentimentIntensityAnalyzer()

ALPHA = 0.6   # weight for original rating


def compute_effective_rating(df: pd.DataFrame,
                             text_col: str = "reviewText",
                             rating_col: str = "overall",
                             alpha: float = ALPHA) -> pd.DataFrame:
    """
    Add 'vader_compound', 'sentiment_scaled', and 'effective_rating' columns.
    """
    df = df.copy()
    df[text_col] = df[text_col].fillna("").astype(str)

    print("  Computing VADER scores for effective ratings...")
    df["vader_compound"] = df[text_col].apply(
        lambda t: _ANALYZER.polarity_scores(t)["compound"]
    )
    # Map compound [-1, 1] → [0, 5] (same scale as star ratings)
    df["sentiment_scaled"] = (df["vader_compound"] + 1) / 2 * 5

    df["effective_rating"] = (
        alpha * df[rating_col].astype(float)
        + (1 - alpha) * df["sentiment_scaled"]
    )
    # Clip to valid range
    df["effective_rating"] = df["effective_rating"].clip(1.0, 5.0)
    return df


# ---------------------------------------------------------------------------
# Step 2–4: Build user-item matrix + SVD factorisation
# ---------------------------------------------------------------------------

def build_user_item_matrix(df: pd.DataFrame,
                            user_col: str = "reviewerID",
                            item_col: str = "asin",
                            rating_col: str = "effective_rating"):
    """
    Returns (matrix, user_index, item_index, df_filtered).
    Filters to users with ≥ 2 ratings and items with ≥ 2 ratings.
    """
    # Filter active users & items for meaningful recommendations
    user_counts = df[user_col].value_counts()
    item_counts = df[item_col].value_counts()
    active_users = user_counts[user_counts >= 2].index
    active_items = item_counts[item_counts >= 2].index
    df_f = df[df[user_col].isin(active_users) & df[item_col].isin(active_items)].copy()

    user_idx = {u: i for i, u in enumerate(df_f[user_col].unique())}
    item_idx = {p: i for i, p in enumerate(df_f[item_col].unique())}

    rows = df_f[user_col].map(user_idx)
    cols = df_f[item_col].map(item_idx)
    vals = df_f[rating_col].values

    matrix = csr_matrix(
        (vals, (rows, cols)),
        shape=(len(user_idx), len(item_idx))
    )
    return matrix, user_idx, item_idx, df_f


def svd_factorisation(matrix: csr_matrix, n_components: int = 20):
    """
    Fit TruncatedSVD and return (svd_model, reconstructed_matrix).
    n_components capped to min(rank-1) to avoid errors on small matrices.
    """
    n_components = min(n_components, min(matrix.shape) - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    U = svd.fit_transform(matrix)           # (n_users, k)
    Vt = svd.components_                    # (k, n_items)
    reconstructed = np.dot(U, Vt)          # (n_users, n_items)
    return svd, reconstructed


# ---------------------------------------------------------------------------
# Step 5: Recommend top-N unseen items for a given user
# ---------------------------------------------------------------------------

def recommend_for_user(user_id: str,
                        reconstructed: np.ndarray,
                        matrix: csr_matrix,
                        user_idx: dict,
                        item_idx: dict,
                        top_n: int = 5) -> list[str]:
    """
    Return top-N item IDs not yet rated by user_id.
    """
    if user_id not in user_idx:
        return []

    u = user_idx[user_id]
    pred_scores = reconstructed[u, :]

    # Mask already-rated items
    rated_items = set(matrix[u].indices)
    inv_item_idx = {v: k for k, v in item_idx.items()}

    scored = [
        (inv_item_idx[i], pred_scores[i])
        for i in range(len(pred_scores))
        if i not in rated_items
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [item for item, _ in scored[:top_n]]


# ---------------------------------------------------------------------------
# Step 6: Evaluation
# ---------------------------------------------------------------------------

def evaluate_recommender(df: pd.DataFrame,
                          user_col: str = "reviewerID",
                          item_col: str = "asin",
                          rating_col: str = "effective_rating",
                          n_components: int = 20,
                          test_size: float = 0.2,
                          seed: int = 42) -> dict:
    """
    Hold out 20% of ratings, train SVD on 80%, compute RMSE on held-out set.
    """
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=seed)

    matrix, user_idx, item_idx, train_f = build_user_item_matrix(
        train_df, user_col, item_col, rating_col
    )
    _, reconstructed = svd_factorisation(matrix, n_components)

    # Predict on test set (only rows/cols that exist in train)
    y_true, y_pred = [], []
    for _, row in test_df.iterrows():
        u = user_idx.get(row[user_col])
        i = item_idx.get(row[item_col])
        if u is not None and i is not None:
            y_true.append(row[rating_col])
            y_pred.append(reconstructed[u, i])

    if len(y_true) == 0:
        return {"rmse": None, "n_predictions": 0}

    y_pred_clipped = np.clip(y_pred, 1.0, 5.0)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred_clipped)))
    return {
        "rmse": round(rmse, 4),
        "n_predictions": len(y_true),
        "n_components_used": n_components,
        "n_users": len(user_idx),
        "n_items": len(item_idx),
    }


# ---------------------------------------------------------------------------
# Rating distribution comparison
# ---------------------------------------------------------------------------

def rating_shift_summary(df: pd.DataFrame,
                          raw_col: str = "overall",
                          eff_col: str = "effective_rating") -> pd.DataFrame:
    """
    Returns a summary DataFrame showing how ratings shifted.
    """
    diff = df[eff_col] - df[raw_col].astype(float)
    return pd.DataFrame({
        "mean_raw": [round(df[raw_col].astype(float).mean(), 3)],
        "mean_effective": [round(df[eff_col].mean(), 3)],
        "mean_shift": [round(diff.mean(), 3)],
        "std_shift": [round(diff.std(), 3)],
        "pct_increased": [round((diff > 0.05).mean() * 100, 1)],
        "pct_decreased": [round((diff < -0.05).mean() * 100, 1)],
        "pct_unchanged": [round((diff.abs() <= 0.05).mean() * 100, 1)],
    })
