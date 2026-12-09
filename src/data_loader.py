"""Dataset download, loading, and raw inspection utilities for CineSense."""

from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.config import RAW_DATA_DIR, RAW_DATASET_PATH

IMDB_PARQUET_URLS = {
    "train": (
        "https://huggingface.co/datasets/stanfordnlp/imdb/resolve/main/"
        "plain_text/train-00000-of-00001.parquet"
    ),
    "test": (
        "https://huggingface.co/datasets/stanfordnlp/imdb/resolve/main/"
        "plain_text/test-00000-of-00001.parquet"
    ),
}


def download_imdb_dataset(output_path: Path = RAW_DATASET_PATH) -> Path:
    """Download the Stanford IMDB 50k dataset and export it as a single CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames = []

    for split, url in IMDB_PARQUET_URLS.items():
        parquet_path = RAW_DATA_DIR / f"imdb_{split}.parquet"
        if not parquet_path.exists():
            response = requests.get(url, timeout=(15, 60))
            response.raise_for_status()
            parquet_path.write_bytes(response.content)

        split_df = pd.read_parquet(parquet_path)
        split_df["split"] = split
        frames.append(split_df)

    combined = pd.concat(frames, ignore_index=True)
    combined["sentiment"] = combined["label"].map({1: "positive", 0: "negative"})
    combined = combined.rename(columns={"text": "review"})
    combined[["review", "sentiment", "label", "split"]].to_csv(output_path, index=False)
    return output_path


def load_raw_dataset(path: Path = RAW_DATASET_PATH, download_if_missing: bool = False) -> pd.DataFrame:
    """Load the raw IMDB movie reviews CSV into a pandas DataFrame."""
    if not path.exists():
        if download_if_missing:
            download_imdb_dataset(path)
        else:
            raise FileNotFoundError(
                f"Raw dataset not found at {path}. Run `python -m src.data_loader` to download it."
            )
    return pd.read_csv(path)


def inspect_raw_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute structural diagnostics for the raw dataset."""
    missing_counts = {col: int(count) for col, count in df.isna().sum().items()}
    duplicate_reviews = int(df.duplicated(subset=["review"]).sum()) if "review" in df.columns else 0
    sentiment_counts = (
        {str(k): int(v) for k, v in df["sentiment"].value_counts(dropna=False).items()}
        if "sentiment" in df.columns
        else {}
    )
    split_counts = (
        {str(k): int(v) for k, v in df["split"].value_counts(dropna=False).items()}
        if "split" in df.columns
        else {}
    )

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": missing_counts,
        "duplicate_reviews": duplicate_reviews,
        "sentiment_distribution": sentiment_counts,
        "split_distribution": split_counts,
    }


def main() -> None:
    """Download if needed, load, and print raw IMDB dataset inspection summary."""
    df = load_raw_dataset(download_if_missing=True)
    summary = inspect_raw_dataset(df)
    print("Raw IMDB Dataset Inspection:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
