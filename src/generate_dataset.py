"""Generate and export a reproducible synthetic dataset."""

import random
from pathlib import Path

import pandas as pd

from src.config import DATASET_PATH, RANDOM_SEED
from src.dataset_templates import TEMPLATE_FAMILIES, TIME_MARKERS, TOPICS
from src.dataset_validator import COLUMNS, validate_dataset
from src.labels import NORMAL_LABEL, SUSPICIOUS_LABEL


def build_dataset(seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    records = []

    for number, family in enumerate(TEMPLATE_FAMILIES, start=1):
        template_id = f"T{number:02d}"
        for category, subjects in TOPICS.items():
            for subject in subjects:
                for when in TIME_MARKERS:
                    for label in (NORMAL_LABEL, SUSPICIOUS_LABEL):
                        template = rng.choice(family[label])
                        text = template.format(
                            subject=subject,
                            Subject=subject[0].upper() + subject[1:],
                            when=when,
                            When=when[0].upper() + when[1:],
                        )
                        records.append({
                            "text": text,
                            "label": label,
                            "category": category,
                            "template_id": template_id,
                        })

    rng.shuffle(records)
    df = pd.DataFrame(records)
    df.insert(0, "id", range(1, len(df) + 1))
    df = df[COLUMNS]
    validate_dataset(df)
    return df


def save_dataset(path: Path = DATASET_PATH, seed: int = RANDOM_SEED) -> pd.DataFrame:
    df = build_dataset(seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


def main() -> None:
    df = save_dataset()
    print(f"Датасет сохранён: {DATASET_PATH}")
    print(f"Публикаций: {len(df)}")
    print(f"Уникальных текстов: {df['text'].nunique()}")
    print("\nРаспределение классов:")
    print(df["label"].value_counts().sort_index().to_string())
    print("\nРаспределение тематик:")
    print(pd.crosstab(df["category"], df["label"]).to_string())
    print("\nВсе проверки пройдены.")


if __name__ == "__main__":
    main()
