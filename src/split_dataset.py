"""Детерминированное разделение целых семейств шаблонов, а не отдельных строк."""

import hashlib
import json
import random
from pathlib import Path

import pandas as pd

from src.config import (
    DATASET_PATH,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VALIDATION_RATIO,
)
from src.dataset_validator import (
    COLUMNS,
    normalize_for_duplicate_check,
    validate_dataset,
)
from src.preprocessing import preprocess_dataset

SPLIT_NAMES = ("train", "validation", "test")
RATIOS = (TRAIN_RATIO, VALIDATION_RATIO, TEST_RATIO)


def validate_splits(splits: dict[str, pd.DataFrame]) -> None:
    """Проверка размеров, сбалансированности, полноты и отсутствия наложения групп/текста."""
    if set(splits) != set(SPLIT_NAMES):
        raise ValueError("Необходимы train, validation и test")
    combined = pd.concat([splits[name] for name in SPLIT_NAMES], ignore_index=True)
    validate_dataset(combined)
    seen_groups = set()
    seen_texts = set()
    for name, ratio in zip(SPLIT_NAMES, RATIOS):
        part = splits[name]
        expected = round(len(combined) * ratio)
        if list(part.columns) != COLUMNS or len(part) != expected:
            raise ValueError(f"Некорректный размер или структура {name}")
        if part["label"].value_counts().to_dict() != {0: expected // 2, 1: expected // 2}:
            raise ValueError(f"Нарушен баланс классов {name}")
        groups = set(part["template_id"])
        texts = set(part["text"].map(normalize_for_duplicate_check))
        if seen_groups & groups or seen_texts & texts:
            raise ValueError("Обнаружено пересечение выборок")
        seen_groups.update(groups)
        seen_texts.update(texts)


def split_dataset(df: pd.DataFrame, seed: int = RANDOM_SEED) -> dict[str, pd.DataFrame]:
    cleaned = preprocess_dataset(df)
    groups = sorted(cleaned["template_id"].unique())
    random.Random(seed).shuffle(groups)
    n_train = round(len(groups) * TRAIN_RATIO)
    n_validation = round(len(groups) * VALIDATION_RATIO)
    boundaries = (groups[:n_train], groups[n_train:n_train+n_validation], groups[n_train+n_validation:])
    splits = {
        name: cleaned.loc[cleaned["template_id"].isin(group_ids)].reset_index(drop=True)
        for name, group_ids in zip(SPLIT_NAMES, boundaries)
    }
    validate_splits(splits)
    return splits


def save_splits(source: Path = DATASET_PATH, output_dir: Path = PROCESSED_DATA_DIR,
                seed: int = RANDOM_SEED) -> dict[str, pd.DataFrame]:
    source, output_dir = Path(source), Path(output_dir)
    splits = split_dataset(pd.read_csv(source, encoding="utf-8-sig"), seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": seed, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "splits": {}}
    for name, part in splits.items():
        path = output_dir / f"{name}.csv"
        part.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")
        manifest["splits"][name] = {
            "rows": len(part), "labels": {str(k): int(v) for k, v in part["label"].value_counts().sort_index().items()},
            "template_ids": sorted(part["template_id"].unique()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (output_dir / "split_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return splits


def load_splits(directory: Path = PROCESSED_DATA_DIR) -> dict[str, pd.DataFrame]:
    splits = {name: pd.read_csv(Path(directory) / f"{name}.csv", encoding="utf-8-sig") for name in SPLIT_NAMES}
    validate_splits(splits)
    return splits


def main() -> None:
    for name, part in save_splits().items():
        print(f"{name}: {len(part)} строк; семейства: {', '.join(sorted(part['template_id'].unique()))}")


if __name__ == "__main__":
    main()
