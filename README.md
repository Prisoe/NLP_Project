# COMP 262 — NLP & Recommender Systems
### Amazon Appliances Sentiment Analysis — Full Project (Phase 1 + Phase 2)

**Group 3** | Prosper Alabi · Mohammed Ali · Olusegun Ezezobor · Chike Okeke · Mo'ath Zaghdad  
**Instructor:** Savita Seharawat | Concordia University · Winter 2025  
**Dataset:** Amazon Appliances 5-core (`Appliances_5.json`) — 2,277 reviews

---

## Project Overview

This project builds a complete NLP pipeline on Amazon Appliances product reviews, progressing from rule-based lexicon analysis (Phase 1) through supervised machine learning, a sentiment-enhanced recommender system, and locally hosted LLM tasks (Phase 2).

| Phase | Approach | Best Result |
|---|---|---|
| Phase 1 | VADER + TextBlob (lexicon) | Macro F1 = 44.33% |
| Phase 2 – ML | Logistic Regression (TF-IDF) | Macro F1 = 96.26% |
| Phase 2 – Rec | Sentiment-enhanced SVD | RMSE = 0.8963 |
| Phase 2 – LLM | BART summarization + Flan-T5 response | 10 summaries + 1 service reply |

---

## Repository Structure

```
.
├── config.py                   # Paths, column names, constants
├── run_phase1.py               # Phase 1 entry point
├── run_phase2.py               # Phase 2 entry point
├── requirements.txt            # Python dependencies
│
├── src/
│   ├── preprocess.py           # Text cleaning pipeline
│   ├── lexicons.py             # VADER + TextBlob scoring
│   ├── splitter.py             # Deterministic train/val/test split
│   ├── resample.py             # Class balancing helpers
│   ├── thresholds.py           # Threshold tuning (grid search)
│   ├── evaluate.py             # Metrics: accuracy, F1, confusion matrix
│   ├── sample_1000.py          # Stratified 1000-review sampler
│   ├── explore.py              # Dataset exploration utilities
│   ├── io_utils.py             # JSON Lines reader
│   ├── report_artifacts.py     # CSV/text output helpers
│   │
│   ├── vectorizer.py           # TF-IDF feature extraction (Phase 2)
│   ├── ml_models.py            # LR, SVM, Naive Bayes, MLP definitions
│   ├── ml_train.py             # Training, grid search, metrics
│   ├── recommender.py          # Sentiment-enhanced SVD recommender
│   └── llm_tasks.py            # BART summarization + Flan-T5 response
│
└── data/
    ├── raw/
    │   └── Appliances_5.json   # Source dataset (not tracked in git)
    └── outputs/
        ├── phase2_ml/          # Model files, confusion matrices, CSVs
        ├── phase2_comparison/  # Lexicon vs ML comparison table
        ├── phase2_recommender/ # Enhanced ratings, SVD evaluation
        └── phase2_llm/         # BART summaries, Flan-T5 response
```

---

## Setup

### 1. Clone and enter the project
```bash
git clone <repo-url>
cd <project-folder>
```

### 2. Create a virtual environment
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt

# Phase 2 ML + recommender (add to requirements or install manually)
pip install scipy joblib

# Phase 2 LLM tasks (large download ~1.8 GB on first run)
pip install transformers torch
```

### 4. Place the dataset
Download `Appliances_5.json` from the course materials and place it at:
```
data/raw/Appliances_5.json
```

---

## Running the Project

### Phase 1 — Lexicon Sentiment Analysis
```bash
python run_phase1.py
```
Runs the full Phase 1 pipeline: preprocessing → VADER + TextBlob scoring → threshold tuning → evaluation. Outputs saved to `data/outputs/`.

---

### Phase 2 — Full Pipeline
```bash
python run_phase2.py
```
Runs all Phase 2 steps: ML training (Steps 11–14) + recommender (Step 15) + LLM tasks (Steps 16–17).

**Run individual steps:**
```bash
python run_phase2.py --steps ml     # Steps 11–14: ML models only
python run_phase2.py --steps rec    # Step 15: Recommender only
python run_phase2.py --steps llm    # Steps 16–17: LLM tasks only
python run_phase2.py --skip-llm     # Steps 11–15, skip LLM download
```

> **Note:** `--steps llm` downloads `facebook/bart-large-cnn` (~1.6 GB) and `google/flan-t5-base` (~250 MB) from Hugging Face on first run. Models are cached locally and do not require re-downloading.

---

## Phase 1 — Methodology

### Labeling
Star ratings → sentiment labels (project specification):
- 4–5 stars → **Positive**
- 3 stars → **Neutral**  
- 1–2 stars → **Negative**

### Class Distribution
After preprocessing: 2,207 reviews — Positive 80.2% · Neutral 19.0% · Negative 0.8% (17 instances)

### Key Challenge: Class Imbalance
With only 17 negative reviews, random splits produced val/test sets with 2–3 negatives, making threshold tuning unstable and macro metrics meaningless.

**Solution — Deterministic negative placement (70/15/15 split):**
- Train: 9 negatives guaranteed
- Validation: 4 negatives guaranteed
- Test: 4 negatives guaranteed

### Preprocessing
| Step | Reason |
|---|---|
| Lowercase | Reduces vocabulary variation |
| Remove URLs | Eliminates non-sentiment noise |
| Strip punctuation (keep apostrophes) | Preserves contractions: "don't", "isn't" |
| Normalize whitespace | Consistent tokenization |
| Filter < 3 words | Removes near-empty reviews |

### Results

Five experimental configurations were tested. The final chosen configuration:

| Model | Accuracy | Macro F1 |
|---|---|---|
| **VADER** (chosen) | 97.33% | **44.33%** |
| TextBlob | 96.67% | 32.99% |

**Final thresholds (tuned on validation):**
- VADER: `neg_t = -0.54`, `pos_t = 0.14`
- TextBlob: `neg_t = -0.26`, `pos_t = 0.02`

---

## Phase 2 — Methodology

### Step 11 — Text Representation: TF-IDF

TF-IDF with bigrams converts review text to a sparse numeric matrix. Configuration:
```
max_features = 30,000
ngram_range  = (1, 2)      # unigrams + bigrams
min_df       = 2            # ignore terms in only 1 document
sublinear_tf = True         # log(1+tf) dampens high-frequency terms
```
Result: 1,199 training documents × 4,209 features. Vectorizer fit on training data only.

**Split:** 60% train / 10% val / 30% test (stratified, seed=42)

### Step 11–13 — Four ML Models

| Model | Key Config | Best Val F1 | Test Accuracy | Test Macro F1 |
|---|---|---|---|---|
| **Logistic Regression** ⭐ | C=5.0, balanced | 88.79% | **99.83%** | **96.26%** |
| **Naive Bayes** ⭐ | alpha=0.01 | 99.45% | 99.50% | 92.09% |
| MLP | layers=(128,64) | 88.79% | 99.67% | 91.60% |
| SVM | C=1.0, balanced | 88.79% | 99.50% | 85.61% |

**Best two selected for detailed reporting: Logistic Regression + Naive Bayes**

#### Logistic Regression — Per-Class (Test)
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 100.00% | 80.00% | 88.89% | 5 |
| Neutral | 100.00% | 100.00% | 100.00% | 114 |
| Positive | 99.79% | 100.00% | 99.90% | 481 |

#### Naive Bayes — Per-Class (Test)
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 62.50% | **100.00%** | 76.92% | 5 |
| Neutral | 100.00% | 99.12% | 99.56% | 114 |
| Positive | 100.00% | 99.58% | 99.79% | 481 |

> **When to use which:** Logistic Regression = best overall. Naive Bayes = best when catching every negative review matters more than avoiding false alarms (e.g., brand monitoring, quality control).

### Step 14 — Lexicon vs. ML Comparison (Same Test Set)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression (ML) | 99.83% | 96.26% |
| Naive Bayes (ML) | 99.50% | 92.09% |
| MLP (ML) | 99.67% | 91.60% |
| SVM (ML) | 99.50% | 85.61% |
| VADER (Lexicon) | 79.64% | 29.55% |
| TextBlob (Lexicon) | 61.39% | 25.48% |

ML models outperform lexicons by **+66 percentage points** in macro F1. Lexicons apply general-purpose heuristics; trained classifiers learn domain-specific signals from appliance review vocabulary.

### Step 15 — Sentiment-Enhanced Recommender System

Raw star ratings are noisy — users sometimes click 5 stars while writing a critical review. We blend each rating with its VADER sentiment score:

```
effective_rating = 0.6 × raw_rating + 0.4 × sentiment_scaled

where: sentiment_scaled = (vader_compound + 1) / 2 × 5   # maps [-1,1] → [1,5]
```

**Rating shift analysis (2,277 reviews):**
- 28.5% of ratings **increased** after sentiment blending
- 35.0% of ratings **decreased**
- 36.5% **unchanged** (text aligned with stars)

**SVD Collaborative Filtering (TruncatedSVD, k=20):**
- Active users (≥2 reviews): 47 | Active items: 37
- Held-out predictions: 449
- **RMSE: 0.8963** (on 1–5 scale, 80/20 train/test split)

### Steps 16–17 — LLM Tasks

Both models run fully offline after first download. No API key required.

#### Step 16 — Abstractive Summarization
**Model:** `facebook/bart-large-cnn` (~1.6 GB)  
**Task:** Summarize 10 reviews (>100 words) to ~50 words each  
**Method:** `BartForConditionalGeneration` — beam search, 4 beams, no-repeat-ngram=3

#### Step 17 — Customer Service Response
**Model:** `google/flan-t5-base` (~250 MB)  
**Task:** Generate an empathetic service-rep reply to a question-type review  
**Prompt:**
```
You are a helpful customer service representative for a home appliance company.
A customer left the following review: "[REVIEW]"
Write a professional, empathetic response addressing their concern in 2-3 sentences.
```

---

## Output Files

```
data/outputs/
├── phase2_ml/
│   ├── models/                         # Saved model .joblib files + TF-IDF vectorizer
│   ├── test_metrics_all_models.csv      # Accuracy, F1 for all 4 models
│   ├── training_summary.csv            # Best hyperparameters per model
│   ├── cm_<model>.csv                  # Confusion matrices
│   └── per_class_<model>.csv           # Per-class precision/recall/F1
│
├── phase2_comparison/
│   └── lexicon_vs_ml_comparison.csv    # Full apples-to-apples comparison table
│
├── phase2_recommender/
│   ├── enhanced_ratings.csv            # Raw + effective ratings for all reviews
│   ├── rating_shift_summary.csv        # % increased / decreased / unchanged
│   ├── svd_evaluation.txt             # RMSE and evaluation metadata
│   └── sample_recommendations.csv     # Top-5 recommendations for sample users
│
└── phase2_llm/
    ├── review_summaries.csv            # 10 BART-generated summaries
    └── service_response.txt           # Flan-T5 customer service reply
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `pandas`, `numpy` | Data manipulation |
| `scikit-learn` | TF-IDF, LR, SVM, MLP, Naive Bayes, SVD, metrics |
| `scipy` | Sparse matrix operations |
| `vaderSentiment` | Phase 1 + Phase 2 sentiment scoring |
| `textblob` | Phase 1 lexicon baseline |
| `joblib` | Model serialization |
| `transformers` | BART + Flan-T5 (Steps 16–17) |
| `torch` | Transformers backend |

Full Phase 1 + Phase 2 ML install:
```bash
pip install pandas numpy scikit-learn scipy vaderSentiment textblob joblib
```

Add LLM support:
```bash
pip install transformers torch
```

---

## Reproducibility

All results are fully reproducible with `random_state=42` used throughout.

```bash
# Reproduce everything from scratch:
python run_phase1.py
python run_phase2.py --steps ml
python run_phase2.py --steps rec
python run_phase2.py --steps llm
```

Key fixed parameters:
- Random seed: `42`
- Phase 1 split: `70/15/15` with deterministic negative placement
- Phase 2 split: `60/10/30` (train/val/test), stratified
- TF-IDF vocab: `4,209` features (corpus-limited from 30,000 cap)
- SVD components: `k=20`
- Sentiment blend weight: `α=0.6`

---

## Key Findings

1. **Class imbalance demands deliberate strategy** — with only 0.8% negative reviews, random splits produce meaningless macro metrics. Deterministic minority-class placement is essential.

2. **Domain-specific training transforms performance** — VADER achieves 29.55% macro F1 on the test set with default thresholds. Logistic Regression on the same set achieves 96.26% — a 66 percentage point gain from having in-domain training data.

3. **Model choice depends on business goal** — Logistic Regression (best overall F1) vs. Naive Bayes (perfect negative recall) serve different use cases. There is no single "best" model without knowing the cost of false positives vs. false negatives.

4. **Star ratings are noisy** — 63.5% of ratings shifted after blending with VADER sentiment, confirming that written reviews carry signal the numeric rating misses.

5. **Local LLMs are viable for production tasks** — BART and Flan-T5 run fully offline after a one-time download, require no API key, and produce coherent domain-appropriate outputs on consumer hardware.
