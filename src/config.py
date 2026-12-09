"""Centralized configuration and directory paths for CineSense."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
NLTK_DATA_DIR = DATA_DIR / "nltk_data"
MODELS_DIR = BASE_DIR / "models"

RAW_DATASET_PATH = RAW_DATA_DIR / "imdb_reviews_raw.csv"
PROCESSED_DATASET_PATH = PROCESSED_DATA_DIR / "imdb_reviews_clean.csv"
CLEANING_REPORT_PATH = PROCESSED_DATA_DIR / "cleaning_report.json"
EDA_SUMMARY_PATH = PROCESSED_DATA_DIR / "eda_summary.json"
MODEL_PIPELINE_PATH = MODELS_DIR / "cinesense_nb_pipeline.joblib"
MODEL_METRICS_PATH = MODELS_DIR / "model_metrics.json"

APP_NAME = "CineSense"
APP_TITLE = "Movie Review Sentiment Analysis Using Naive Bayes"
APP_VERSION = "1.0.0"
