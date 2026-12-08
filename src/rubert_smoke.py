"""Выполняем реальные шаги оптимизации ЦП только на небольших сбалансированных подмножествах данных."""
import argparse
import json
import platform
import statistics
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from src.config import MAX_SEQUENCE_LENGTH, RANDOM_SEED, REPORTS_DIR
from src.rubert_data import RubertDataset, make_loader
from src.rubert_model import (
    configure_cpu,
    load_pretrained_classifier,
    load_tokenizer,
    parameter_counts,
)
from src.rubert_training import evaluate_epoch, make_optimizer, train_epoch
from src.training_data import load_development_data


def balanced_subset(frame, count, seed=RANDOM_SEED):
    if count < 2 or count % 2 or count > len(frame):
        raise ValueError('Размер подвыборки должен быть положительным чётным числом')
    parts = [frame.loc[frame['label'] == label].sample(n=count//2, random_state=seed)
             for label in (0, 1)]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description='Пробное дообучение RuBERT на CPU')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--train-samples', type=int, default=64)
    parser.add_argument('--val-samples', type=int, default=32)
    parser.add_argument('--max-length', type=int, default=MAX_SEQUENCE_LENGTH)
    parser.add_argument('--local-only', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1 or not 2 <= args.max_length <= 512:
        parser.error('Некорректные threads, batch-size или max-length')
    configure_cpu(args.threads)
    train, val, manifest = load_development_data()
    train_small = balanced_subset(train, args.train_samples)
    val_small = balanced_subset(val, args.val_samples)
    print('Загрузка токенизатора и предобученных весов...', flush=True)
    tokenizer = load_tokenizer(args.local_only)
    model = load_pretrained_classifier(args.local_only)
    counts = parameter_counts(model)
    print(f'Параметры: {counts}; устройство: {next(model.parameters()).device}', flush=True)
    train_loader = make_loader(RubertDataset(train_small, tokenizer, args.max_length),
                               tokenizer, args.batch_size, shuffle=True)
    val_loader = make_loader(RubertDataset(val_small, tokenizer, args.max_length),
                             tokenizer, args.batch_size)
    optimizer = make_optimizer(model)
    print('Пробное обучение; первый шаг может выполняться дольше остальных.', flush=True)
    def progress(step):
        print(f"Шаг {step['step']}/{len(train_loader)}: loss={step['loss']:.4f}; {step['seconds']:.2f} с", flush=True)
    start = perf_counter()
    result = train_epoch(model, train_loader, optimizer, on_step=progress)
    train_seconds = perf_counter() - start
    start = perf_counter()
    validation = evaluate_epoch(model, val_loader)
    validation_seconds = perf_counter() - start
    full_steps = [s for s in result['steps'] if s['rows'] == args.batch_size]
    stable = full_steps[1:] or full_steps or result['steps']
    seconds_per_row = statistics.median(s['seconds']/s['rows'] for s in stable)
    # Только аппроксимация; валидация и контрольные точки не учитываются при оценке только по обучающей выборке.
    report = {'kind': 'smoke_only', 'settings': vars(args), 'torch': torch.__version__,
              'platform': platform.platform(), 'parameters': counts,
              'train': result, 'validation_subset': validation,
              'train_seconds': train_seconds, 'validation_seconds': validation_seconds,
              'estimated_train_epoch_seconds': seconds_per_row * len(train),
              'estimated_validation_epoch_seconds': validation_seconds / len(val_small) * len(val),
              'split_hashes': {n: manifest['splits'][n]['sha256'] for n in ('train', 'validation')}}
    path = Path(REPORTS_DIR) / f'rubert_smoke_b{args.batch_size}_t{args.threads}_l{args.max_length}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(f"Оценка времени Train за эпоху: {report['estimated_train_epoch_seconds']/60:.1f} мин")
    print(f"Оценка времени Validation за эпоху: {report['estimated_validation_epoch_seconds']/60:.1f} мин")
    print(f'Отчёт: {path}\nВеса пробной модели НЕ сохранены; Test не использован.')


if __name__ == '__main__':
    main()
