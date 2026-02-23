import re
import pandas as pd

def label_from_rating(r):
    try:
        r = float(r)
    except Exception:
        return None
    if r >= 4:
        return "positive"
    if r == 3:
        return "neutral"
    if r <= 2:
        return "negative"
    return None

def clean_text(s: str) -> str:
    s = "" if s is None else str(s)
    s = s.lower()
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"[^a-z0-9\s']", " ", s)  # keep apostrophes
    s = re.sub(r"\s+", " ", s).strip()
    return s

def flatten_style(style_obj) -> str:
    """
    style is a dict like {"Style:": " Dryer Vent"} or {"Size:": " 6-Foot"}.
    Convert it to a clean string so it can be analyzed/explored if needed.
    """
    if not isinstance(style_obj, dict):
        return ""
    parts = []
    for k, v in style_obj.items():
        k = str(k).strip()
        v = str(v).strip()
        parts.append(f"{k} {v}".strip())
    return " | ".join(parts)

def preprocess(df: pd.DataFrame, col_text: str, col_summary: str, col_rating: str) -> pd.DataFrame:
    df = df.copy()

    # ---- Flatten nested style ----
    if "style" in df.columns:
        df["style_flat"] = df["style"].apply(flatten_style)
    else:
        df["style_flat"] = ""

    # ---- Parse reviewTime into datetime (optional but good for exploration) ----
    # Example format: "08 22, 2013"
    if "reviewTime" in df.columns:
        df["reviewTime_dt"] = pd.to_datetime(df["reviewTime"], format="%m %d, %Y", errors="coerce")

    # ---- Combine summary + reviewText (your chosen text fields) ----
    text = df[col_text].fillna("").astype(str) if col_text in df.columns else ""
    summ = df[col_summary].fillna("").astype(str) if col_summary in df.columns else ""
    df["text_raw"] = text.str.strip()
    df["summary_raw"] = summ.str.strip()

    # ---- Label ----
    df["sentiment_label"] = df[col_rating].apply(label_from_rating)

    # ---- Clean ----
    df["text_clean"] = df["text_raw"].apply(clean_text)
    df["text_len_words"] = df["text_clean"].apply(lambda x: len(x.split()))

    # Drop empty/very short reviews + missing labels
    df = df[df["text_len_words"] >= 3].reset_index(drop=True)
    df = df[df["sentiment_label"].notna()].reset_index(drop=True)

    return df
