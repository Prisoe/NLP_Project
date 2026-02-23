import pandas as pd

def stratified_sample(df: pd.DataFrame, n: int, seed: int, label_col: str = "sentiment_label") -> pd.DataFrame:
    """
    Stratified sampling that guarantees minority classes are represented.
    Strategy:
      - take ALL negatives (or all of smallest class)
      - then take as many neutrals as possible
      - fill the rest with positives
    """
    df = df.copy()

    counts = df[label_col].value_counts()
    classes = counts.index.tolist()

    # sort classes by size (smallest first)
    classes_sorted = sorted(classes, key=lambda c: counts[c])

    picked = []

    # 1) take all of smallest class (typically negative)
    smallest = classes_sorted[0]
    df_small = df[df[label_col] == smallest]
    picked.append(df_small)

    remaining = n - len(df_small)
    if remaining <= 0:
        return df_small.sample(n=n, random_state=seed).reset_index(drop=True)

    # 2) take as many as possible from next class (typically neutral)
    if len(classes_sorted) > 1:
        second = classes_sorted[1]
        df_second = df[df[label_col] == second]
        take_second = min(len(df_second), remaining)
        picked.append(df_second.sample(n=take_second, random_state=seed))
        remaining -= take_second

    # 3) fill remaining from the largest class (typically positive)
    if remaining > 0:
        largest = classes_sorted[-1]
        df_large = df[df[label_col] == largest]
        picked.append(df_large.sample(n=remaining, random_state=seed))

    out = pd.concat(picked, ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
