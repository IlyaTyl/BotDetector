"""Проверка контрольной выборки без запуска моделей."""
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

CONTROL = Path(__file__).resolve().parents[1] / 'control' / 'v1.csv'
DIGEST = 'e35c2ccf15a2188452b2bf23093f7220342ca85e1f5c566ecc4fa963b84ff202'


def key(text):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold().replace('ё', 'е')))


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source, strict=True)
        if 'text' not in (reader.fieldnames or []):
            raise ValueError(f'{path}: отсутствует text')
        return list(reader)


def validate(rows):
    if len(rows) != 300:
        raise ValueError('Ожидается 300 записей')
    counts, seen = Counter(), set()
    for i, row in enumerate(rows, 1):
        if set(row) != {'id', 'text', 'label', 'category'} or row['id'] != f'C{i:03}':
            raise ValueError(f'Некорректная схема или id в записи {i}')
        text = key(row['text'] or '')
        if not text or text in seen:
            raise ValueError(f'Пустой текст или повтор в записи {i}')
        seen.add(text)
        if row['label'] not in ('0', '1') or not (row['category'] or '').strip():
            raise ValueError(f'Ошибка разметки в записи {i}')
        counts[row['category'], row['label']] += 1
    if len({c for c, _ in counts}) != 10 or set(counts.values()) != {15}:
        raise ValueError('Ожидается по 15 примеров каждого класса в каждой из 10 тем')


def load_control(path=CONTROL):
    rows = read_rows(path)
    validate(rows)
    canonical = json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()
    if hashlib.sha256(canonical).hexdigest() != DIGEST:
        raise ValueError('Нарушена контрольная сумма v1')
    return rows


def compare(rows, sources):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    texts = [key(r['text']) for r in rows]
    external = [key(t) for t in sources]
    overlap = set(texts) & set(external)
    if overlap:
        raise ValueError(f'Найдено совпадений с исходными данными: {len(overlap)}')
    matrix = TfidfVectorizer(analyzer='char', ngram_range=(3, 5)).fit_transform(texts + external)
    n = len(rows)
    internal = cosine_similarity(matrix[:n])
    internal.flat[::n+1] = 0
    peak = 0
    for start in range(n, matrix.shape[0], 500):
        peak = max(peak, cosine_similarity(matrix[:n], matrix[start:start+500]).max())
    print(f'Максимум сходства внутри v1: {internal.max():.4f}, с исходными: {peak:.4f}')
    if max(internal.max(), peak) >= 0.85:
        raise ValueError('Высокое символьное сходство, проверьте тексты вручную')


def main():
    from src.config import DATASET_PATH, PROCESSED_DATA_DIR
    rows = load_control()
    paths = [DATASET_PATH] + [PROCESSED_DATA_DIR / f'{s}.csv' for s in ('train', 'validation', 'test')]
    sources = set()
    for path in paths:
        data = read_rows(path)
        if not data or any(not key(r['text'] or '') for r in data):
            raise ValueError(f'{path}: пустые данные')
        print(path.name, len(data))
        sources.update(r['text'] for r in data)
    compare(rows, sorted(sources))
    print('Проверка v1 пройдена. 300 публикаций, 150 + 150, точных пересечений нет.')


if __name__ == '__main__':
    main()
