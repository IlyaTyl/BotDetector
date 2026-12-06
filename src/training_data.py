"""Загружаем только разделы разработки, проверяя их записанные хэши."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.config import DATASET_SIZE, PROCESSED_DATA_DIR, TRAIN_RATIO, VALIDATION_RATIO
from src.dataset_validator import COLUMNS, normalize_for_duplicate_check


def load_development_data(directory: Path = PROCESSED_DATA_DIR):
    directory = Path(directory)
    manifest = json.loads((directory / 'split_manifest.json').read_text(encoding='utf-8'))
    frames = []
    for name, ratio in (('train', TRAIN_RATIO), ('validation', VALIDATION_RATIO)):
        path = directory / f'{name}.csv'
        entry = manifest['splits'][name]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'Контрольная сумма {name}.csv не совпадает с манифестом')
        frame = pd.read_csv(path, encoding='utf-8-sig', keep_default_na=False)
        expected = round(DATASET_SIZE * ratio)
        if list(frame.columns) != COLUMNS or len(frame) != expected or entry['rows'] != expected:
            raise ValueError(f'Некорректная структура или размер {name}')
        if frame['label'].value_counts().to_dict() != {0: expected // 2, 1: expected // 2}:
            raise ValueError(f'Некорректный баланс классов {name}')
        if sorted(frame['template_id'].unique()) != entry['template_ids']:
            raise ValueError(f'Некорректные семейства {name}')
        if not frame['text'].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
            raise ValueError(f'Пустой текст в {name}')
        if frame['id'].duplicated().any() or frame['text'].map(normalize_for_duplicate_check).duplicated().any():
            raise ValueError(f'Дубликаты в {name}')
        frames.append(frame)
    train, validation = frames
    for column in ('id', 'template_id'):
        if set(train[column]) & set(validation[column]):
            raise ValueError(f'Пересечение выборок по {column}')
    if set(train['text'].map(normalize_for_duplicate_check)) & set(validation['text'].map(normalize_for_duplicate_check)):
        raise ValueError('Пересечение текстов между выборками')
    return train, validation, manifest
