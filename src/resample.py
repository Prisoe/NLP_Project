import pandas as pd

def resample_train(
    train_df: pd.DataFrame,
    label_col: str = "sentiment_label",
    target_per_class: int = 200,
    seed: int = 42
) -> pd.DataFrame:
    """
    Balance TRAIN only:
      - undersample majority classes
      - oversample minority classes (with replacement)
    Returns a shuffled balanced dataframe.
    """
    parts = []
    for label in ["negative", "neutral", "positive"]:
        subset = train_df[train_df[label_col] == label]
        if subset.empty:
            continue

        if len(subset) >= target_per_class:
            parts.append(subset.sample(n=target_per_class, random_state=seed))
        else:
            parts.append(subset.sample(n=target_per_class, replace=True, random_state=seed))

    out = pd.concat(parts, ignore_index=True)
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out
