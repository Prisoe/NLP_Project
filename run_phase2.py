"""
run_phase2.py  –  Phase 2 entry point.

Covers steps 11–17 of the project spec:
  11. ML Sentiment Analysis (LR, SVM, NB, MLP) with TF-IDF
  12. Training process notes
  13. Testing + metrics
  14. Apples-to-apples comparison: Lexicon vs ML on the SAME test set
  15. Recommender system (sentiment-enhanced collaborative filtering)
  16. LLM summarisation of 10 long reviews → 50 words each
  17. LLM service-rep response to a question-type review

Usage:
    python run_phase2.py                  # full run (all steps)
    python run_phase2.py --skip-llm       # skip steps 16-17 (saves ~10 min download)
    python run_phase2.py --steps ml       # only ML models (11-14)
    python run_phase2.py --steps rec      # only recommender (15)
    python run_phase2.py --steps llm      # only LLM tasks (16-17)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse

import config as C
from src.io_utils import read_dataset
from src.preprocess import preprocess
from src.report_artifacts import save_df, save_text
from src.lexicons import vader_score, textblob_score
from src.evaluate import metrics_table, confusion_df as lex_confusion_df
from src.vectorizer import fit_vectorizer
from src.ml_models import get_logistic_regression, get_svm, get_naive_bayes, get_mlp, save_model
from src.ml_train import (
    train_model, predict, full_metrics, confusion_df, per_class_df,
    grid_search_lr, grid_search_svm, grid_search_nb, grid_search_mlp,
)
from src.recommender import (
    compute_effective_rating, build_user_item_matrix, svd_factorisation,
    recommend_for_user, evaluate_recommender, rating_shift_summary,
)

LABELS = ["negative", "neutral", "positive"]

# ─── Threshold helpers (reuse from Phase 1 logic) ─────────────────────────

def apply_thresholds(score, neg_t, pos_t):
    if score <= neg_t:
        return "negative"
    if score >= pos_t:
        return "positive"
    return "neutral"


# ─── Data preparation ──────────────────────────────────────────────────────

def load_and_prepare(min_reviews: int = 2000, seed: int = 42):
    """
    Load raw data, preprocess, and return a stratified subset of min_reviews.
    Step 11a: minimum 2000 reviews.
    """
    raw_path = Path(C.DATA_RAW_DIR) / C.RAW_FILE
    df_raw = read_dataset(raw_path)
    print(f"  Raw dataset: {len(df_raw):,} reviews")

    df = preprocess(df_raw, C.COL_REVIEW_TEXT, C.COL_SUMMARY, C.COL_RATING)
    print(f"  After preprocessing: {len(df):,} reviews")

    # Step 11a: use full dataset (2277 > 2000 threshold)
    # Stratified sample to ensure class balance matches full distribution
    if len(df) > min_reviews:
        from sklearn.model_selection import train_test_split
        # Keep at least min_reviews or everything if smaller
        frac = min(1.0, min_reviews / len(df))
        if frac < 1.0:
            df, _ = train_test_split(
                df, train_size=min_reviews, stratify=df["sentiment_label"],
                random_state=seed
            )
    print(f"  Working dataset: {len(df):,} reviews")
    print(f"  Class distribution:\n{df['sentiment_label'].value_counts().to_string()}\n")
    return df


def split_data(df, seed: int = 42):
    """
    Step 11d: Stratified 70/30 split.
    We carve off 30% as test, and from the remaining 70% we hold out a
    validation slice for grid search (10% of total = ~14% of train).
    """
    from sklearn.model_selection import train_test_split

    X = df["text_clean"].values
    y = df["sentiment_label"].values

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=0.143,   # ≈ 10% of total
        stratify=y_trainval,
        random_state=seed
    )
    print(f"  Split sizes  → train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ─── Step 11: ML Modelling ────────────────────────────────────────────────

def run_ml_pipeline(df: pd.DataFrame, out_dir: Path, seed: int = 42):
    """Steps 11–13: train, tune, test four ML models on TF-IDF features."""

    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / "models"
    models_dir.mkdir(exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, seed)

    # ── TF-IDF vectorisation ──────────────────────────────────────────────
    print("\n[Step 11c] Fitting TF-IDF vectoriser on training data...")
    vec = fit_vectorizer(
        X_train,
        save_path=models_dir / "tfidf_vectorizer.joblib"
    )
    X_tr_vec  = vec.transform(X_train)
    X_val_vec = vec.transform(X_val)
    X_te_vec  = vec.transform(X_test)
    print(f"  Vocabulary size: {len(vec.vocabulary_):,}")
    print(f"  Feature matrix shape (train): {X_tr_vec.shape}")

    # Save split info
    save_text(
        out_dir / "split_info.txt",
        f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}\n"
        f"Vocab: {len(vec.vocabulary_):,}\n",
    )

    # ── Grid search + training ────────────────────────────────────────────
    models_info = {}

    print("\n[Step 11e / 12] Grid-searching and training all four models...")

    # 1. Logistic Regression
    print("  → Logistic Regression...")
    lr_model, lr_params = grid_search_lr(X_tr_vec, y_train, X_val_vec, y_val)
    save_model(lr_model, models_dir / "logistic_regression.joblib")
    models_info["logistic_regression"] = lr_params

    # 2. SVM
    print("  → SVM (LinearSVC + Platt calibration)...")
    svm_model, svm_params = grid_search_svm(X_tr_vec, y_train, X_val_vec, y_val)
    save_model(svm_model, models_dir / "svm.joblib")
    models_info["svm"] = svm_params

    # 3. Naive Bayes (needs non-negative; TF-IDF with sublinear_tf is non-negative)
    print("  → Naive Bayes...")
    nb_model, nb_params = grid_search_nb(X_tr_vec, y_train, X_val_vec, y_val)
    save_model(nb_model, models_dir / "naive_bayes.joblib")
    models_info["naive_bayes"] = nb_params

    # 4. MLP
    print("  → MLP (Neural Network)...")
    mlp_model, mlp_params = grid_search_mlp(X_tr_vec, y_train, X_val_vec, y_val)
    save_model(mlp_model, models_dir / "mlp.joblib")
    models_info["mlp"] = mlp_params

    # Save training summary (step 12)
    training_summary = pd.DataFrame([
        {"model": k, **v} for k, v in models_info.items()
    ])
    save_df(training_summary, out_dir / "training_summary.csv")
    print("\n  Best hyperparameters found:")
    print(training_summary.to_string(index=False))

    # ── Test evaluation (step 13) ─────────────────────────────────────────
    print("\n[Step 13] Evaluating all models on test set...")

    all_models = {
        "logistic_regression": lr_model,
        "svm": svm_model,
        "naive_bayes": nb_model,
        "mlp": mlp_model,
    }

    test_results = []
    for name, model in all_models.items():
        preds = predict(model, X_te_vec)
        m = full_metrics(y_test, preds)
        m["model"] = name
        test_results.append(m)

        cm = confusion_df(y_test, preds)
        save_df(cm, out_dir / f"cm_{name}.csv")

        pc = per_class_df(y_test, preds)
        save_df(pc, out_dir / f"per_class_{name}.csv")

        print(f"  {name:25s}  acc={m['accuracy']:.4f}  f1_macro={m['f1_macro']:.4f}")

    test_df_results = pd.DataFrame(test_results)[
        ["model", "accuracy", "precision_macro", "recall_macro", "f1_macro",
         "precision_weighted", "recall_weighted", "f1_weighted"]
    ]
    save_df(test_df_results, out_dir / "test_metrics_all_models.csv")

    # Identify best two by macro F1
    sorted_results = sorted(test_results, key=lambda x: x["f1_macro"], reverse=True)
    best_two = [r["model"] for r in sorted_results[:2]]
    print(f"\n  Best two models (macro F1): {best_two[0]} and {best_two[1]}")
    save_text(out_dir / "best_two_models.txt", "\n".join(best_two))

    return vec, all_models, X_te_vec, y_test, best_two, test_df_results


# ─── Step 14: Apples-to-apples comparison ────────────────────────────────

def run_comparison(df_raw: pd.DataFrame, vec, all_models: dict,
                   X_te_vec, y_test, out_dir: Path, seed: int = 42):
    """
    Build the same test set for lexicon and ML models, run all, compare.

    Design:
      We use the same text_clean column that both lexicons and ML models
      operate on. The Phase 1 VADER and TextBlob were tuned on a 1000-sample
      stratified sample; for a fair comparison we regenerate predictions on
      the SAME test rows used for ML (X_test) using the standard thresholds.
    """
    print("\n[Step 14] Running apples-to-apples comparison...")
    out_dir.mkdir(parents=True, exist_ok=True)

    # We need the original text to run lexicons on the same test rows
    df = preprocess(df_raw, C.COL_REVIEW_TEXT, C.COL_SUMMARY, C.COL_RATING)
    from sklearn.model_selection import train_test_split

    # Replicate the same split (same seed)
    X_all = df["text_clean"].values
    y_all = df["sentiment_label"].values
    _, X_test_raw, _, y_test_chk = train_test_split(
        X_all, y_all, test_size=0.30, stratify=y_all, random_state=seed
    )

    # VADER predictions (standard thresholds -0.05 / +0.05)
    vader_preds = [
        apply_thresholds(vader_score(t), -0.05, 0.05) for t in X_test_raw
    ]
    # TextBlob predictions
    textblob_preds = [
        apply_thresholds(textblob_score(t), -0.05, 0.05) for t in X_test_raw
    ]

    comparison_rows = []

    for name, preds in [("VADER (lexicon)", vader_preds), ("TextBlob (lexicon)", textblob_preds)]:
        m = full_metrics(y_test_chk, preds)
        m["model"] = name
        comparison_rows.append(m)
        cm = lex_confusion_df(y_test_chk, preds)
        save_df(cm, out_dir / f"cm_{name.split()[0].lower()}_comparison.csv")

    for name, model in all_models.items():
        preds = predict(model, X_te_vec)
        m = full_metrics(y_test, preds)
        m["model"] = f"{name} (ML)"
        comparison_rows.append(m)

    comp_df = pd.DataFrame(comparison_rows)[
        ["model", "accuracy", "precision_macro", "recall_macro", "f1_macro",
         "precision_weighted", "recall_weighted", "f1_weighted"]
    ].sort_values("f1_macro", ascending=False).reset_index(drop=True)

    save_df(comp_df, out_dir / "lexicon_vs_ml_comparison.csv")
    print(comp_df.to_string(index=False))
    return comp_df


# ─── Step 15: Recommender system ─────────────────────────────────────────

def run_recommender(df_raw: pd.DataFrame, out_dir: Path):
    print("\n[Step 15] Building sentiment-enhanced recommender system...")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Enhance ratings
    df_enh = compute_effective_rating(
        df_raw, text_col=C.COL_REVIEW_TEXT, rating_col=C.COL_RATING
    )
    save_df(df_enh[[C.COL_USER, C.COL_PRODUCT, C.COL_RATING,
                     "vader_compound", "sentiment_scaled", "effective_rating"]],
            out_dir / "enhanced_ratings.csv")

    # Rating shift summary
    shift = rating_shift_summary(df_enh, C.COL_RATING, "effective_rating")
    save_df(shift, out_dir / "rating_shift_summary.csv")
    print(f"  Rating shift summary:\n{shift.to_string(index=False)}")

    # Evaluate SVD recommender
    print("  Evaluating SVD collaborative filtering...")
    eval_results = evaluate_recommender(
        df_enh,
        user_col=C.COL_USER,
        item_col=C.COL_PRODUCT,
        rating_col="effective_rating",
        n_components=20,
    )
    save_text(out_dir / "svd_evaluation.txt", str(eval_results))
    print(f"  SVD evaluation: {eval_results}")

    # Build full matrix + get sample recommendations
    matrix, user_idx, item_idx, df_f = build_user_item_matrix(
        df_enh, C.COL_USER, C.COL_PRODUCT, "effective_rating"
    )
    _, reconstructed = svd_factorisation(matrix, n_components=min(20, min(matrix.shape)-1))

    # Sample recommendations for 3 users
    sample_users = list(user_idx.keys())[:3]
    recs = {}
    for u in sample_users:
        recs[u] = recommend_for_user(u, reconstructed, matrix, user_idx, item_idx, top_n=5)

    recs_df = pd.DataFrame([
        {"user": u, "recommended_items": ", ".join(r)} for u, r in recs.items()
    ])
    save_df(recs_df, out_dir / "sample_recommendations.csv")
    print(f"  Sample recommendations saved.")

    return df_enh, eval_results


# ─── Steps 16-17: LLM tasks ──────────────────────────────────────────────

def run_llm_tasks(df_raw: pd.DataFrame, out_dir: Path):
    print("\n[Steps 16-17] Running LLM tasks...")
    out_dir.mkdir(parents=True, exist_ok=True)

    from src.llm_tasks import (
        select_long_reviews, select_question_review,
        summarise_review, generate_service_response,
    )

    df = preprocess(df_raw, C.COL_REVIEW_TEXT, C.COL_SUMMARY, C.COL_RATING)

    # ── Step 16: Summarise 10 long reviews ────────────────────────────────
    print("\n  [Step 16] Selecting 10 reviews > 100 words...")
    long_reviews = select_long_reviews(df, text_col="text_raw", n=10, min_words=100)

    summaries = []
    for i, row in long_reviews.iterrows():
        original = row["text_raw"]
        n_words  = len(original.split())
        print(f"    Review {i+1} ({n_words} words) → summarising...")
        try:
            summary = summarise_review(original, max_new_tokens=80)
        except Exception as e:
            summary = f"[Error: {e}]"
        summaries.append({
            "review_idx": i,
            "original_length_words": n_words,
            "original_text": original[:300] + "...",
            "summary_50w": summary,
        })
        print(f"    Summary: {summary[:120]}...")

    sum_df = pd.DataFrame(summaries)
    save_df(sum_df, out_dir / "review_summaries.csv")
    print(f"  Summaries saved to {out_dir}/review_summaries.csv")

    # ── Step 17: Service rep response ────────────────────────────────────
    print("\n  [Step 17] Selecting a question-type review...")
    q_row = select_question_review(df, text_col="text_raw")
    q_text = q_row["text_raw"]
    print(f"    Review: {q_text[:200]}...")
    try:
        response = generate_service_response(q_text)
    except Exception as e:
        response = f"[Error: {e}]"

    print(f"    Response: {response}")
    result = {
        "review_text": q_text,
        "service_response": response,
    }
    save_text(
        out_dir / "service_response.txt",
        f"REVIEW:\n{q_text}\n\nSERVICE RESPONSE:\n{response}\n",
    )
    return sum_df, result


# ─── Main ─────────────────────────────────────────────────────────────────

def main(run_ml=True, run_rec=True, run_llm=True):
    print("=" * 60)
    print("  COMP 262 – Phase 2")
    print("=" * 60)

    # Common paths
    ml_out   = Path(C.DATA_OUTPUTS_DIR) / "phase2_ml"
    comp_out = Path(C.DATA_OUTPUTS_DIR) / "phase2_comparison"
    rec_out  = Path(C.DATA_OUTPUTS_DIR) / "phase2_recommender"
    llm_out  = Path(C.DATA_OUTPUTS_DIR) / "phase2_llm"

    # Always load raw data
    raw_path = Path(C.DATA_RAW_DIR) / C.RAW_FILE
    df_raw = read_dataset(raw_path)

    if run_ml:
        print("\n── ML Pipeline (Steps 11–14) ──────────────────────────────")
        df = load_and_prepare(min_reviews=2000)
        vec, all_models, X_te_vec, y_test, best_two, test_results = run_ml_pipeline(
            df, ml_out, seed=C.RANDOM_SEED
        )
        comp_df = run_comparison(
            df_raw, vec, all_models, X_te_vec, y_test, comp_out, seed=C.RANDOM_SEED
        )
        # Final best two summary
        print(f"\n  ✓ Best two models for report: {best_two}")
        print(f"  ✓ ML outputs saved to: {ml_out}")
        print(f"  ✓ Comparison table saved to: {comp_out}")

    if run_rec:
        print("\n── Recommender System (Step 15) ────────────────────────────")
        run_recommender(df_raw, rec_out)
        print(f"  ✓ Recommender outputs saved to: {rec_out}")

    if run_llm:
        print("\n── LLM Tasks (Steps 16–17) ─────────────────────────────────")
        run_llm_tasks(df_raw, llm_out)
        print(f"  ✓ LLM outputs saved to: {llm_out}")

    print("\n" + "=" * 60)
    print("  Phase 2 complete!")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-llm", action="store_true",
                        help="Skip LLM tasks (steps 16-17)")
    parser.add_argument("--steps", choices=["all", "ml", "rec", "llm"],
                        default="all",
                        help="Which steps to run")
    args = parser.parse_args()

    if args.steps == "ml":
        main(run_ml=True, run_rec=False, run_llm=False)
    elif args.steps == "rec":
        main(run_ml=False, run_rec=True, run_llm=False)
    elif args.steps == "llm":
        main(run_ml=False, run_rec=False, run_llm=True)
    else:
        main(
            run_ml=True,
            run_rec=True,
            run_llm=not args.skip_llm,
        )
