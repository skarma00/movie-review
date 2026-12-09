"""TF-IDF + Multinomial Naive Bayes training, evaluation, and persistence for CineSense."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.config import MODEL_METRICS_PATH, MODEL_PIPELINE_PATH
from src.preprocessing import load_processed_dataset


def build_pipeline(
    max_features: int = 50000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
    alpha: float = 1.0,
) -> Pipeline:
    """Create the TF-IDF + Multinomial Naive Bayes Scikit-learn pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=ngram_range,
                    min_df=min_df,
                    sublinear_tf=True,
                ),
            ),
            ("classifier", MultinomialNB(alpha=alpha)),
        ]
    )


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Perform a stratified train/test split on cleaned movie reviews."""
    clean_df = df.dropna(subset=["clean_review", "label"]).copy()
    X = clean_df["clean_review"].astype(str)
    y = clean_df["label"].astype(int)
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def _downsample_roc(
    fpr: np.ndarray, tpr: np.ndarray, max_points: int = 250
) -> dict[str, list[float]]:
    """Downsample ROC curve coordinates evenly while keeping exact endpoints."""
    if len(fpr) <= max_points:
        return {
            "fpr": [round(float(x), 6) for x in fpr],
            "tpr": [round(float(y), 6) for y in tpr],
        }
    indices = np.linspace(0, len(fpr) - 1, num=max_points, dtype=int)
    return {
        "fpr": [round(float(fpr[i]), 6) for i in indices],
        "tpr": [round(float(tpr[i]), 6) for i in indices],
    }


def _extract_top_features(pipeline: Pipeline, top_n: int = 15) -> dict[str, list[dict[str, Any]]]:
    """Identify the most informative n-grams for Positive vs Negative classes."""
    vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]
    classifier: MultinomialNB = pipeline.named_steps["classifier"]
    feature_names = vectorizer.get_feature_names_out()

    # class 0 = negative, class 1 = positive
    neg_log_prob = classifier.feature_log_prob_[0]
    pos_log_prob = classifier.feature_log_prob_[1]
    log_odds = pos_log_prob - neg_log_prob

    top_pos_idx = np.argsort(log_odds)[-top_n:][::-1]
    top_neg_idx = np.argsort(log_odds)[:top_n]

    return {
        "positive": [
            {"feature": str(feature_names[i]), "log_odds": round(float(log_odds[i]), 4)}
            for i in top_pos_idx
        ],
        "negative": [
            {"feature": str(feature_names[i]), "log_odds": round(float(log_odds[i]), 4)}
            for i in top_neg_idx
        ],
    }


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.Series,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Evaluate the trained pipeline on the held-out stratified test set."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=["Negative", "Positive"],
        output_dict=True,
    )
    report_text = classification_report(
        y_test,
        y_pred,
        target_names=["Negative", "Positive"],
        digits=4,
    )

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = float(roc_auc_score(y_test, y_prob))
    vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(auc_score, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "roc_curve": _downsample_roc(fpr, tpr),
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "top_features": _extract_top_features(pipeline),
    }


def train_and_evaluate(
    df: pd.DataFrame | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    max_features: int = 50000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
    alpha: float = 1.0,
    model_path: Path = MODEL_PIPELINE_PATH,
    metrics_path: Path = MODEL_METRICS_PATH,
    save: bool = True,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train TF-IDF + MultinomialNB on stratified split, evaluate, and save artifacts."""
    dataset = df if df is not None else load_processed_dataset()
    X_train, X_test, y_train, y_test = split_dataset(
        dataset, test_size=test_size, random_state=random_state
    )

    pipeline = build_pipeline(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        alpha=alpha,
    )
    pipeline.fit(X_train, y_train)

    metrics = evaluate_model(pipeline, X_test, y_test)
    metrics["dataset_split"] = {
        "total_samples": int(len(X_train) + len(X_test)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_size_ratio": test_size,
        "random_state": random_state,
        "stratified": True,
        "train_class_distribution": {
            "negative": int((y_train == 0).sum()),
            "positive": int((y_train == 1).sum()),
        },
        "test_class_distribution": {
            "negative": int((y_test == 0).sum()),
            "positive": int((y_test == 1).sum()),
        },
    }
    metrics["hyperparameters"] = {
        "vectorizer": "TfidfVectorizer",
        "max_features": max_features,
        "ngram_range": list(ngram_range),
        "min_df": min_df,
        "sublinear_tf": True,
        "classifier": "MultinomialNB",
        "alpha": alpha,
    }

    if save:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, model_path, compress=3)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return pipeline, metrics


def load_model_pipeline(path: Path = MODEL_PIPELINE_PATH) -> Pipeline:
    """Load the saved Joblib TF-IDF + MultinomialNB pipeline."""
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `python -m src.model` first."
        )
    return joblib.load(path)


def load_model_metrics(path: Path = MODEL_METRICS_PATH) -> dict[str, Any]:
    """Load the saved model evaluation metrics JSON."""
    if not path.exists():
        raise FileNotFoundError(
            f"Model metrics not found at {path}. Run `python -m src.model` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    """Train, evaluate, and persist the Phase 3 Naive Bayes sentiment model."""
    _, metrics = train_and_evaluate(save=True)
    split_info = metrics["dataset_split"]

    print("CineSense Phase 3 — Model Training & Evaluation Complete")
    print(
        f"  Stratified Split: {split_info['train_samples']} train / "
        f"{split_info['test_samples']} test"
    )
    print(f"  TF-IDF Vocabulary Size: {metrics['vocabulary_size']:,}")
    print(f"  Accuracy : {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall   : {metrics['recall']:.4f}")
    print(f"  F1-Score : {metrics['f1_score']:.4f}")
    print(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")
    print(f"  Confusion Matrix (rows=[Neg, Pos], cols=[Pred Neg, Pred Pos]): {metrics['confusion_matrix']}")
    print("\nClassification Report:\n" + metrics["classification_report_text"])
    print(f"Saved pipeline to: {MODEL_PIPELINE_PATH}")
    print(f"Saved metrics  to: {MODEL_METRICS_PATH}")


if __name__ == "__main__":
    main()
