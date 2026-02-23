import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def basic_exploration(df: pd.DataFrame, out_dir: Path, col_user: str, col_product: str, col_rating: str, col_text: str):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Missing values
    missing = df.isna().sum().sort_values(ascending=False)
    missing.to_csv(out_dir / "missing_values.csv")

    # Basic counts/averages
    summary = {
        "num_rows": len(df),
        "num_users": int(df[col_user].nunique()) if col_user in df.columns else None,
        "num_products": int(df[col_product].nunique()) if col_product in df.columns else None,
        "rating_mean": float(df[col_rating].mean()) if col_rating in df.columns else None,
        "rating_std": float(df[col_rating].std()) if col_rating in df.columns else None,
    }

    # Date range (from unixReviewTime if present)
    if "unixReviewTime" in df.columns:
        df["_dt"] = pd.to_datetime(df["unixReviewTime"], unit="s", errors="coerce")
        summary["date_min"] = str(df["_dt"].min())
        summary["date_max"] = str(df["_dt"].max())

    pd.Series(summary).to_csv(out_dir / "basic_counts_averages.csv")

    # Verified distribution
    if "verified" in df.columns:
        verified_counts = df["verified"].value_counts(dropna=False)
        verified_counts.to_csv(out_dir / "verified_distribution.csv")

    # Rating distribution
    if col_rating in df.columns:
        rating_counts = df[col_rating].value_counts().sort_index()
        rating_counts.to_csv(out_dir / "rating_distribution.csv")
        plt.figure()
        plt.bar(rating_counts.index.astype(str), rating_counts.values)
        plt.title("Rating Distribution")
        plt.xlabel("rating")
        plt.ylabel("count")
        plt.savefig(out_dir / "rating_distribution.png", dpi=200, bbox_inches="tight")
        plt.close()

    # Review length distribution
    text_series = df[col_text].fillna("").astype(str) if col_text in df.columns else pd.Series([], dtype=str)
    lengths = text_series.apply(lambda x: len(x.split()))
    lengths.describe(percentiles=[0.5, 0.9, 0.95, 0.99]).to_csv(out_dir / "review_length_stats.csv")

    plt.figure()
    plt.hist(lengths, bins=50)
    plt.title("Review Length Distribution (words)")
    plt.xlabel("words")
    plt.ylabel("count")
    plt.savefig(out_dir / "review_length_hist.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Top 20 longest
    if col_text in df.columns:
        longest = df.assign(review_len_words=lengths).sort_values("review_len_words", ascending=False).head(20)
        longest.to_csv(out_dir / "top20_longest_reviews.csv", index=False)

    # Duplicates
    dup_text = int(df.duplicated(subset=[col_text]).sum()) if col_text in df.columns else None
    dup_user_product_text = int(df.duplicated(subset=[col_user, col_product, col_text]).sum()) if all(c in df.columns for c in [col_user, col_product, col_text]) else None
    pd.Series({
        "duplicate_reviewText_count": dup_text,
        "duplicate_user_product_text_count": dup_user_product_text
    }).to_csv(out_dir / "duplicates_summary.csv")

    # Reviews per product
    if col_product in df.columns:
        per_product = df.groupby(col_product).size().sort_values(ascending=False)
        per_product.describe().to_csv(out_dir / "reviews_per_product_stats.csv")
        per_product.head(20).to_csv(out_dir / "top20_products_by_reviews.csv")

        plt.figure()
        plt.hist(per_product.values, bins=50)
        plt.title("Distribution: #Reviews per Product")
        plt.xlabel("reviews per product")
        plt.ylabel("count of products")
        plt.savefig(out_dir / "reviews_per_product_hist.png", dpi=200, bbox_inches="tight")
        plt.close()

    # Reviews per user
    if col_user in df.columns:
        per_user = df.groupby(col_user).size().sort_values(ascending=False)
        per_user.describe().to_csv(out_dir / "reviews_per_user_stats.csv")
        per_user.head(20).to_csv(out_dir / "top20_users_by_reviews.csv")

        plt.figure()
        plt.hist(per_user.values, bins=50)
        plt.title("Distribution: #Reviews per User")
        plt.xlabel("reviews per user")
        plt.ylabel("count of users")
        plt.savefig(out_dir / "reviews_per_user_hist.png", dpi=200, bbox_inches="tight")
        plt.close()

    # Style analysis (optional but useful)
    if "style" in df.columns:
        # number of rows that have a style dict
        style_present = df["style"].apply(lambda x: isinstance(x, dict)).value_counts()
        style_present.to_csv(out_dir / "style_present_counts.csv")
