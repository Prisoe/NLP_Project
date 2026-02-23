import pandas as pd

def deterministic_split(df, split_mode="60_20_20", label_col="sentiment_label", seed=42):
    """
    Deterministic split with explicit negative allocation so val/test don't end up with 2-3 negatives.

    Assumes df is your 1000-sample dataframe.

    For negatives (total ~17):
      - 60/20/20 => train=9, val=4, test=4
      - 70/15/15 => train=9, val=4, test=4 (same idea; the extra train capacity goes to pos/neu)

    The rest (neutral/positive) are filled to match the split sizes.
    """
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    if split_mode == "60_20_20":
        train_size, val_size, test_size = 600, 200, 200
    elif split_mode == "70_15_15":
        train_size, val_size, test_size = 700, 150, 150
    else:
        raise ValueError("split_mode must be '60_20_20' or '70_15_15'")

    neg = df[df[label_col] == "negative"].reset_index(drop=True)
    neu = df[df[label_col] == "neutral"].reset_index(drop=True)
    pos = df[df[label_col] == "positive"].reset_index(drop=True)

    # Force negative allocation (best you can do with 17)
    n_train_neg, n_val_neg, n_test_neg = 9, 4, 4
    if len(neg) < (n_train_neg + n_val_neg + n_test_neg):
        # fallback if dataset has fewer negatives than expected
        n_train_neg = max(1, int(0.6 * len(neg)))
        rem = len(neg) - n_train_neg
        n_val_neg = rem // 2
        n_test_neg = rem - n_val_neg

    neg_train = neg.iloc[:n_train_neg]
    neg_val   = neg.iloc[n_train_neg:n_train_neg + n_val_neg]
    neg_test  = neg.iloc[n_train_neg + n_val_neg:n_train_neg + n_val_neg + n_test_neg]

    # Remaining sizes after placing negatives
    train_needed = train_size - len(neg_train)
    val_needed   = val_size - len(neg_val)
    test_needed  = test_size - len(neg_test)

    # Fill TRAIN: neutrals first then positives (neutral is harder class)
    neu_train = neu.iloc[:min(len(neu), train_needed)]
    train_needed -= len(neu_train)
    pos_train = pos.iloc[:train_needed]

    # Remaining pools
    neu_rem = neu.iloc[len(neu_train):].reset_index(drop=True)
    pos_rem = pos.iloc[len(pos_train):].reset_index(drop=True)

    # Fill VAL
    neu_val = neu_rem.iloc[:min(len(neu_rem), val_needed)]
    val_needed -= len(neu_val)
    pos_val = pos_rem.iloc[:val_needed]

    neu_rem2 = neu_rem.iloc[len(neu_val):].reset_index(drop=True)
    pos_rem2 = pos_rem.iloc[len(pos_val):].reset_index(drop=True)

    # Fill TEST
    neu_test = neu_rem2.iloc[:min(len(neu_rem2), test_needed)]
    test_needed -= len(neu_test)
    pos_test = pos_rem2.iloc[:test_needed]

    train_df = pd.concat([neg_train, neu_train, pos_train], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val_df   = pd.concat([neg_val, neu_val, pos_val], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    test_df  = pd.concat([neg_test, neu_test, pos_test], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    return train_df, val_df, test_df
