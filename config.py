from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_INTERIM_DIR = BASE_DIR / "data" / "interim"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
DATA_SAMPLES_DIR = BASE_DIR / "data" / "samples"
DATA_OUTPUTS_DIR = BASE_DIR / "data" / "outputs"

# Input file (JSON Lines: one JSON object per line)
RAW_FILE = "Appliances_5.json"

# Amazon reviews schema (confirmed in your file)
COL_REVIEW_TEXT = "reviewText"
COL_SUMMARY = "summary"
COL_RATING = "overall"
COL_USER = "reviewerID"
COL_PRODUCT = "asin"

RANDOM_SEED = 42
SAMPLE_SIZE = 1000

LABEL_POS = "positive"
LABEL_NEU = "neutral"
LABEL_NEG = "negative"
