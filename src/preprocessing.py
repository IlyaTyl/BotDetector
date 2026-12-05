"""Упрощенная общая предварительная обработка; сохранение осмысленного стиля текста."""

import unicodedata

import pandas as pd

from src.dataset_validator import validate_dataset


def clean_text(text: str) -> str:
    """Нормализуем юникод и пробелы без изменения регистра или знаков препинания."""
    if not isinstance(text, str):
        raise TypeError("Текст должен быть строкой")
    return " ".join(unicodedata.normalize("NFC", text).split())


def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Вернем очищенную копию и убедимся, что соглашение о передаче данных по-прежнему действует."""
    validate_dataset(df)
    result = df.copy()
    result["text"] = result["text"].map(clean_text)
    validate_dataset(result)
    return result
