"""Описательные текстовые функции для EDA, а не входные данные классификатора."""

import re
from collections import Counter

import pandas as pd

WORD_PATTERN = re.compile(r"[^\W\d_]+(?:[-‑][^\W\d_]+)*", re.UNICODE)


def tokenize_words(text: str) -> list[str]:
    return WORD_PATTERN.findall(text.casefold())


def extract_text_features(text: str) -> dict[str, int | float]:
    words = tokenize_words(text)
    letters = [char for char in text if char.isalpha()]
    return {
        "char_count": len(text),
        "word_count": len(words),
        "exclamation_count": text.count("!"),
        "question_count": text.count("?"),
        "uppercase_ratio": sum(char.isupper() for char in letters) / len(letters) if letters else 0.0,
        "repeated_word_ratio": (len(words) - len(set(words))) / len(words) if words else 0.0,
    }


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame([extract_text_features(text) for text in df["text"]], index=df.index)
    return pd.concat([df[["id", "label", "category", "template_id"]], features], axis=1)


def top_words(texts, limit: int = 15) -> dict[str, int]:
    counts = Counter(word for text in texts for word in tokenize_words(text))
    return dict(counts.most_common(limit))
