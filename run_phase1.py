from pathlib import Path
import pandas as pd

import config as C
from src.io_utils import read_dataset
from src.explore import basic_exploration
from src.preprocess import preprocess
from src.sample_1000 import stratified_sample
from src.lexicons import vader_score, textblob_score
from src.evaluate import metrics_table, confusion_df
from src.report_artifacts import save_df, save_text
from src.thresholds import best_thresholds
from src.resample import resample_train
from src.splitter import deterministic_split

# Choose one:
# "60_20_20" or "70_15_15"
SPLIT_MODE = "70_15_15"

# Objectives to compare
OBJECTIVES = ["macro_f1", "macro_recall", "weighted_fn_f1"]

# Weights for weighted_fn_f1 (negative + neutral weighted more)
CLASS_WEIGHTS = {"negative": 0.45, "neutral": 0.45, "positive": 0.10}

def apply_thresholds(score, neg_t, pos_t):
    if score <= neg_t:
        return "negative"
    if score >= pos_t:
        return "positive"
    return "neutral"

def evaluate_thresholds_on_df(df, score_col, y_col, thresholds):
    neg_t, pos_t = thresholds
    preds = df[score_col].apply(lambda s: apply_thresholds(s, neg_t, pos_t))
    y_true = df[y_col].astype(str).values
    m = metrics_table(y_true, preds)
    return preds, m

def main():
    raw_path = Path(C.DATA_RAW_DIR) / C.RAW_FILE
    df_raw = read_dataset(raw_path)

    # ---- Exploration ----
    basic_exploration(
        df_raw,
        C.DATA_OUTPUTS_DIR / "exploration",
        C.COL_USER,
        C.COL_PRODUCT,
        C.COL_RATING,
        C.COL_REVIEW_TEXT,
    )

    # ---- Preprocess + labeling ----
    df_prep = preprocess(df_raw, C.COL_REVIEW_TEXT, C.COL_SUMMARY, C.COL_RATING)
    save_df(df_prep, C.DATA_PROCESSED_DIR / "phase1_preprocessed.csv")

    # ---- Sample 1000 (stratified) ----
    df_s = stratified_sample(df_prep, C.SAMPLE_SIZE, C.RANDOM_SEED, label_col="sentiment_label")
    df_s = df_s.reset_index(drop=True)
    save_df(df_s, C.DATA_SAMPLES_DIR / "sample_1000.csv")

    # ---- Compute lexicon scores once ----
    df_s["vader_compound"] = df_s["text_clean"].apply(vader_score)
    df_s["textblob_polarity"] = df_s["text_clean"].apply(textblob_score)

    # ---- Deterministic split to control negative placement ----
    train_df, val_df, test_df = deterministic_split(
        df_s,
        split_mode=SPLIT_MODE,
        label_col="sentiment_label",
        seed=C.RANDOM_SEED
    )

    save_df(train_df, C.DATA_SAMPLES_DIR / f"train_{SPLIT_MODE}.csv")
    save_df(val_df, C.DATA_SAMPLES_DIR / f"val_{SPLIT_MODE}.csv")
    save_df(test_df, C.DATA_SAMPLES_DIR / f"test_{SPLIT_MODE}.csv")

    # ---- Balance TRAIN only (keep for analysis / future work) ----
    train_bal = resample_train(
        train_df,
        label_col="sentiment_label",
        target_per_class=200,
        seed=C.RANDOM_SEED
    )
    save_df(train_bal, C.DATA_SAMPLES_DIR / f"train_{SPLIT_MODE}_balanced.csv")

    # =========================================================
    # ✅ Tune thresholds on VALIDATION with multiple objectives
    # =========================================================
    y_val = val_df["sentiment_label"].astype(str).values

    tuned = []  # store thresholds and val scores

    for obj in OBJECTIVES:
        # VADER
        best_v, score_v = best_thresholds(
            val_df["vader_compound"].values,
            y_val,
            objective=obj,
            class_weights=CLASS_WEIGHTS
        )
        tuned.append({"model": "VADER", "objective": obj, "neg_t": best_v[0], "pos_t": best_v[1], "val_objective_score": score_v})

        # TextBlob
        best_t, score_t = best_thresholds(
            val_df["textblob_polarity"].values,
            y_val,
            objective=obj,
            class_weights=CLASS_WEIGHTS
        )
        tuned.append({"model": "TextBlob", "objective": obj, "neg_t": best_t[0], "pos_t": best_t[1], "val_objective_score": score_t})

    tuned_df = pd.DataFrame(tuned)
    save_df(tuned_df, C.DATA_OUTPUTS_DIR / "tuned_thresholds_by_objective.csv")

    print("\n=== Tuned thresholds on VAL (by objective) ===")
    print(tuned_df.to_string(index=False))

    # =========================================================
    # ✅ Evaluate each objective on TEST (final comparison)
    # =========================================================
    y_test = test_df["sentiment_label"].astype(str).values
    results = []

    for row in tuned:
        model = row["model"]
        obj = row["objective"]
        neg_t = row["neg_t"]
        pos_t = row["pos_t"]

        if model == "VADER":
            score_col = "vader_compound"
        else:
            score_col = "textblob_polarity"

        preds = test_df[score_col].apply(lambda s: apply_thresholds(s, neg_t, pos_t))
        m = metrics_table(y_test, preds)

        results.append({
            "model": model,
            "objective": obj,
            "neg_t": neg_t,
            "pos_t": pos_t,
            **m
        })

    obj_comp = pd.DataFrame(results)
    save_df(obj_comp, C.DATA_OUTPUTS_DIR / "objective_comparison_test.csv")

    print("\n=== TEST comparison across objectives ===")
    print(obj_comp.to_string(index=False))

    # =========================================================
    # Keep your original "final" outputs using macro_f1 objective
    # =========================================================
    # pick the macro_f1 thresholds as your default final comparison output
    vader_f1 = next(r for r in tuned if r["model"] == "VADER" and r["objective"] == "macro_f1")
    text_f1 = next(r for r in tuned if r["model"] == "TextBlob" and r["objective"] == "macro_f1")

    test_df_out = test_df.copy()
    test_df_out["vader_pred"] = test_df_out["vader_compound"].apply(lambda s: apply_thresholds(s, vader_f1["neg_t"], vader_f1["pos_t"]))
    test_df_out["textblob_pred"] = test_df_out["textblob_polarity"].apply(lambda s: apply_thresholds(s, text_f1["neg_t"], text_f1["pos_t"]))

    vader_cm = confusion_df(test_df_out["sentiment_label"].astype(str), test_df_out["vader_pred"])
    tb_cm = confusion_df(test_df_out["sentiment_label"].astype(str), test_df_out["textblob_pred"])

    # metrics_comparison.csv (macro_f1 objective)
    vader_metrics = metrics_table(test_df_out["sentiment_label"].astype(str), test_df_out["vader_pred"])
    tb_metrics = metrics_table(test_df_out["sentiment_label"].astype(str), test_df_out["textblob_pred"])

    comp = pd.DataFrame([
        {"model": f"VADER (macro_f1, {SPLIT_MODE})", "neg_t": vader_f1["neg_t"], "pos_t": vader_f1["pos_t"], **vader_metrics},
        {"model": f"TextBlob (macro_f1, {SPLIT_MODE})", "neg_t": text_f1["neg_t"], "pos_t": text_f1["pos_t"], **tb_metrics},
    ])

    save_df(comp, C.DATA_OUTPUTS_DIR / "metrics_comparison.csv")
    vader_cm.to_csv(C.DATA_OUTPUTS_DIR / "vader_confusion_matrix.csv", index=True, encoding="utf-8")
    tb_cm.to_csv(C.DATA_OUTPUTS_DIR / "textblob_confusion_matrix.csv", index=True, encoding="utf-8")
    save_df(test_df_out, C.DATA_OUTPUTS_DIR / f"test_with_predictions_{SPLIT_MODE}.csv")

    # ---- VAL metrics (macro_f1 objective sanity check) ----
    val_df_out = val_df.copy()
    val_df_out["vader_pred"] = val_df_out["vader_compound"].apply(lambda s: apply_thresholds(s, vader_f1["neg_t"], vader_f1["pos_t"]))
    val_df_out["textblob_pred"] = val_df_out["textblob_polarity"].apply(lambda s: apply_thresholds(s, text_f1["neg_t"], text_f1["pos_t"]))

    vader_val_metrics = metrics_table(val_df_out["sentiment_label"].astype(str), val_df_out["vader_pred"])
    tb_val_metrics = metrics_table(val_df_out["sentiment_label"].astype(str), val_df_out["textblob_pred"])

    val_comp = pd.DataFrame([
        {"model": f"VADER (val macro_f1, {SPLIT_MODE})", **vader_val_metrics},
        {"model": f"TextBlob (val macro_f1, {SPLIT_MODE})", **tb_val_metrics},
    ])
    save_df(val_comp, C.DATA_OUTPUTS_DIR / "val_metrics.csv")

    # Summary
    summary = []
    summary.append(f"PHASE 1 SUMMARY ({SPLIT_MODE} + Balanced TRAIN + Objective Search)")
    summary.append(f"Raw rows: {len(df_raw)}")
    summary.append(f"Preprocessed rows: {len(df_prep)}")
    summary.append(f"Sample size: {len(df_s)}")
    summary.append(f"Train/Val/Test sizes: {len(train_df)}/{len(val_df)}/{len(test_df)}")
    summary.append(f"Balanced train size: {len(train_bal)} (target_per_class=200)")
    summary.append("")
    summary.append("Saved:")
    summary.append("  data/outputs/tuned_thresholds_by_objective.csv")
    summary.append("  data/outputs/objective_comparison_test.csv")
    summary.append("  data/outputs/metrics_comparison.csv (macro_f1 baseline)")
    summary.append("")

    save_text(C.DATA_OUTPUTS_DIR / "phase1_summary.txt", "\n".join(summary))
    print("\n".join(summary))
    print("\nSaved outputs to:", C.DATA_OUTPUTS_DIR)

if __name__ == "__main__":
    main()
