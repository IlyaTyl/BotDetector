"""Подтверждение соответствия синтетического набора данных."""

import unicodedata

import pandas as pd

from src.config import DATASET_SIZE, NORMAL_SAMPLES, SUSPICIOUS_SAMPLES
from src.dataset_templates import TEMPLATE_FAMILIES, TOPICS
from src.labels import NORMAL_LABEL, SUSPICIOUS_LABEL

COLUMNS = ["id", "text", "label", "category", "template_id"]


def normalize_for_duplicate_check(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split())


def validate_dataset(df: pd.DataFrame) -> None:
    """Вызов ValueError, если набор данных нарушает свою объявленную структуру."""
    if list(df.columns) != COLUMNS:
        raise ValueError("Некорректная структура столбцов")
    if len(df) != DATASET_SIZE:
        raise ValueError("Некорректный объём датасета")
    if not pd.api.types.is_integer_dtype(df["id"]) or set(df["id"]) != set(range(1, DATASET_SIZE + 1)):
        raise ValueError("Некорректные идентификаторы")
    if not df["text"].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("Обнаружены пустые или некорректные тексты")
    if df["text"].map(normalize_for_duplicate_check).duplicated().any():
        raise ValueError("Обнаружены дубликаты текстов")
    expected = {NORMAL_LABEL: NORMAL_SAMPLES, SUSPICIOUS_LABEL: SUSPICIOUS_SAMPLES}
    if not pd.api.types.is_integer_dtype(df["label"]) or df["label"].value_counts().to_dict() != expected:
        raise ValueError("Нарушен баланс классов")
    if df["category"].isna().any() or set(df["category"]) != set(TOPICS):
        raise ValueError("Некорректные категории")
    expected_ids = {f"T{i:02d}" for i in range(1, len(TEMPLATE_FAMILIES) + 1)}
    if df["template_id"].isna().any() or set(df["template_id"]) != expected_ids:
        raise ValueError("Некорректные семейства шаблонов")
    counts = df.groupby(["category", "template_id", "label"]).size()
    if len(counts) != 200 or not counts.eq(50).all():
        raise ValueError("Нарушен баланс категорий и семейств шаблонов")
