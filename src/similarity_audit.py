"""Проверка лексического сходства с перекрестным разделением в ограниченной памяти без подгонки."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

from src.config import REPORTS_DIR
from src.split_dataset import load_splits

BATCH_SIZE = 128
THRESHOLDS = (0.8, 0.9)


def make_vectorizer() -> HashingVectorizer:
    return HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=2**20,
                             alternate_sign=False, binary=True, norm="l2", dtype=np.float32)


def compare_splits(reference: pd.DataFrame, query: pd.DataFrame, batch_size: int = BATCH_SIZE) -> dict:
    """Compare each query to its most similar reference, by cosine similarity."""
    if batch_size <= 0 or reference.empty or query.empty:
        raise ValueError("Необходимы непустые выборки и положительный размер пакета")
    vectorizer = make_vectorizer()
    ref = vectorizer.transform(reference["text"])
    queries = vectorizer.transform(query["text"])
    maxima = []
    for start in range(0, len(query), batch_size):
        scores = (queries[start:start+batch_size] @ ref.T).toarray()
        maxima.extend(np.clip(scores.max(axis=1), 0.0, 1.0).tolist())
    values = np.asarray(maxima)
    return {
        "reference_rows": len(reference), "query_rows": len(query),
        "mean_nearest_similarity": float(values.mean()),
        "median_nearest_similarity": float(np.median(values)),
        "max_nearest_similarity": float(values.max()),
        "thresholds": {str(t): {"count": int((values >= t).sum()), "fraction": float((values >= t).mean())} for t in THRESHOLDS},
    }


def run_audit(splits: dict[str, pd.DataFrame], output_path: Path = REPORTS_DIR / "similarity_audit.json") -> dict:
    result = {
        "method": "cosine similarity of binary hashed character 3-5 grams, L2 normalized",
        "comparisons": {
            "validation_vs_train": compare_splits(splits["train"], splits["validation"]),
            "test_vs_train": compare_splits(splits["train"], splits["test"]),
            "test_vs_validation": compare_splits(splits["validation"], splits["test"]),
        },
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    print(json.dumps(run_audit(load_splits()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
