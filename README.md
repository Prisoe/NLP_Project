# COMP262 Phase 1 - Appliances (Group 3)

## What this repo does (Phase 1)
1) Loads the Appliances reviews dataset (JSON Lines format)
2) Performs dataset exploration (counts, missing values, distributions, review length stats, duplicates)
3) Creates sentiment labels from rating:
   - 4-5 = positive
   - 3 = neutral
   - 1-2 = negative
4) Samples 1000 reviews (seeded)
5) Runs 2 lexicon models (VADER + TextBlob) and evaluates them
6) Exports all artifacts needed for the Phase 1 report/presentation

## Setup
python -m venv .venv
# activate venv
pip install -r requirements.txt

## Data
Place your JSON dataset at:
data/raw/Appliances_5.json

## Run
python run_phase1.py

## Outputs
- data/outputs/exploration/* (plots + CSV stats)
- data/processed/phase1_preprocessed.csv
- data/samples/sample_1000.csv
- data/outputs/sample_1000_with_predictions.csv
- data/outputs/metrics_comparison.csv
- data/outputs/*confusion_matrix*.csv
- data/outputs/phase1_summary.txt
