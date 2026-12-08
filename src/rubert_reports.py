"""Кривые обучения только на валидации и воспроизводимый выбор модели."""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.labels import LABEL_NAMES
from src.metrics import TARGETS, target_checks


def select_best(history):
    if not history:
        raise ValueError('История обучения пуста')
    # Python max сохраняет первый результат при точном равенстве.
    return max(history, key=lambda row: (row['validation']['f1'], row['validation']['accuracy']))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temp.replace(path)


def save_reports(history, metadata, reports_dir, figures_dir, model_hashes):
    reports_dir, figures_dir = Path(reports_dir), Path(figures_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    best = select_best(history)
    summary = {'model': metadata['model_name'], 'scope': 'validation', 'metadata': metadata,
               'selection': 'max F1, then accuracy, then earliest epoch', 'best_epoch': best['epoch'],
               'best': best['validation'], 'targets': TARGETS,
               'target_checks': target_checks(best['validation']), 'model_hashes': model_hashes}
    write_json(reports_dir / 'rubert_validation.json', summary)
    write_json(reports_dir / 'rubert_history.json', history)
    rows = [{'epoch': r['epoch'], 'train_loss': r['train_loss'], 'val_loss': r['validation']['loss'],
             **{k: r['validation'][k] for k in ('accuracy','precision','recall','f1')},
             'train_seconds': r['train_seconds'], 'validation_seconds': r['validation_seconds'],
             'lr_end': r['lr_end']} for r in history]
    frame = pd.DataFrame(rows)
    frame.to_csv(reports_dir / 'rubert_history.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    fig, ax = plt.subplots(figsize=(7,4))
    ax.plot(frame.epoch, frame.train_loss, marker='o', label='Train')
    ax.plot(frame.epoch, frame.val_loss, marker='o', label='Validation')
    ax.set(xlabel='Эпоха', ylabel='Cross-Entropy Loss', title='RuBERT — динамика потерь', xticks=frame.epoch)
    ax.legend(); fig.tight_layout(); fig.savefig(figures_dir/'rubert_loss.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4))
    for key in ('accuracy','precision','recall','f1'):
        ax.plot(frame.epoch, frame[key], marker='o', label=key)
    ax.set(xlabel='Эпоха', ylabel='Значение метрики', ylim=(0,1.05), xticks=frame.epoch, title='RuBERT — Validation')
    ax.legend(); fig.tight_layout(); fig.savefig(figures_dir/'rubert_validation_metrics.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,5))
    sns.heatmap(best['validation']['confusion_matrix'], annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=[LABEL_NAMES[0],LABEL_NAMES[1]], yticklabels=[LABEL_NAMES[0],LABEL_NAMES[1]], ax=ax)
    ax.set(xlabel='Предсказанный класс', ylabel='Истинный класс', title=f"RuBERT — Validation, эпоха {best['epoch']}")
    fig.tight_layout(); fig.savefig(figures_dir/'rubert_validation_confusion.png', dpi=180, bbox_inches='tight'); plt.close(fig)
    return summary
