"""Общая токенизация для обучения CPU и аудит токенов только для разработки."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import MAX_SEQUENCE_LENGTH, RANDOM_SEED, REPORTS_DIR
from src.preprocessing import clean_text
from src.rubert_model import configure_cpu, load_tokenizer
from src.training_data import load_development_data


class RubertDataset(Dataset):
    """Tokenize once, keep variable-length sequences and integer labels."""
    def __init__(self, frame, tokenizer, max_length=MAX_SEQUENCE_LENGTH):
        if not 2 <= max_length <= 512:
            raise ValueError('max_length должен быть от 2 до 512')
        self.items = []
        for start in range(0, len(frame), 256):
            part = frame.iloc[start:start+256]
            texts = [clean_text(t) for t in part['text']]
            if any(not t for t in texts):
                raise ValueError('Обнаружен пустой текст')
            labels = part['label'].tolist()
            if any(label not in (0, 1) for label in labels):
                raise ValueError('Некорректная метка')
            encoded = tokenizer(texts, truncation=True, max_length=max_length,
                                padding=False, add_special_tokens=True)
            for i, label in enumerate(labels):
                self.items.append({**{k: v[i] for k, v in encoded.items()},
                                   'labels': int(label)})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return dict(self.items[index])


def collate_batch(items, tokenizer):
    # Отдельные метки перед динамическим заполнением; CrossEntropyLoss ожидает int64.
    labels = torch.tensor([item['labels'] for item in items], dtype=torch.long)
    features = [{k: v for k, v in item.items() if k != 'labels'} for item in items]
    batch = tokenizer.pad(features, padding=True, return_tensors='pt')
    batch['labels'] = labels
    return batch


def make_loader(dataset, tokenizer, batch_size=8, shuffle=False, seed=RANDOM_SEED):
    from functools import partial
    if batch_size < 1:
        raise ValueError('batch_size должен быть положительным')
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      collate_fn=partial(collate_batch, tokenizer=tokenizer),
                      generator=torch.Generator().manual_seed(seed))


def summarize_lengths(lengths, max_length=MAX_SEQUENCE_LENGTH):
    arr = np.asarray(lengths, dtype=np.int64)
    if not arr.size:
        raise ValueError('Выборка пуста')
    return {'rows': int(arr.size), 'min': int(arr.min()), 'max': int(arr.max()),
            'mean': float(arr.mean()), 'p50': float(np.percentile(arr, 50)),
            'p95': float(np.percentile(arr, 95)), 'p99': float(np.percentile(arr, 99)),
            'max_length': max_length, 'would_truncate': int((arr > max_length).sum()),
            'truncation_ratio': float((arr > max_length).mean())}


def audit_lengths(frame, tokenizer, max_length=MAX_SEQUENCE_LENGTH):
    lengths = []
    for start in range(0, len(frame), 256):
        texts = [clean_text(t) for t in frame.iloc[start:start+256]['text']]
        encoded = tokenizer(texts, truncation=False, padding=False, add_special_tokens=True)
        lengths.extend(map(len, encoded['input_ids']))
    return summarize_lengths(lengths, max_length)


def main():
    parser = argparse.ArgumentParser(description='Анализ длины токенизированных Train и Validation')
    parser.add_argument('--max-length', type=int, default=MAX_SEQUENCE_LENGTH)
    parser.add_argument('--local-only', action='store_true')
    args = parser.parse_args()
    if not 2 <= args.max_length <= 512:
        parser.error('--max-length должен быть от 2 до 512')
    configure_cpu(4)
    train, val, manifest = load_development_data()
    tokenizer = load_tokenizer(args.local_only)
    report = {name: audit_lengths(frame, tokenizer, args.max_length)
              for name, frame in [('train', train), ('validation', val)]}
    report['split_hashes'] = {name: manifest['splits'][name]['sha256']
                              for name in ('train', 'validation')}
    path = Path(REPORTS_DIR) / 'rubert_token_lengths.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'Отчёт: {path}')


if __name__ == '__main__':
    main()
