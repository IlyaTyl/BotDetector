"""Прочитать и проверить данные о разделении замороженных тестов и разработки."""
import hashlib
from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DATA_DIR
from src.split_dataset import validate_splits
from src.training_data import load_development_data


def load_test_data(directory=PROCESSED_DATA_DIR):
    directory = Path(directory)
    train, val, manifest = load_development_data(directory)
    path = directory / 'test.csv'
    entry = manifest['splits']['test']
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
        raise ValueError('Контрольная сумма Test не совпадает')
    test = pd.read_csv(path, encoding='utf-8-sig', keep_default_na=False)
    validate_splits({'train': train, 'validation': val, 'test': test})
    if len(test) != entry['rows'] or sorted(test.template_id.unique()) != entry['template_ids']:
        raise ValueError('Test не соответствует манифесту')
    return test, manifest


def verify_provenance(manifest, baseline_report, rubert_manifest, rubert_report):
    hashes = {name: manifest['splits'][name]['sha256'] for name in ('train', 'validation')}
    if baseline_report['scope'] != 'validation' or rubert_report['scope'] != 'validation':
        raise ValueError('Ожидаются отчёты Validation')
    if any(baseline_report[name+'_sha256'] != digest for name, digest in hashes.items()):
        raise ValueError('Baseline: другие обучающие данные')
    if rubert_manifest['metadata']['split_hashes'] != hashes or rubert_report['metadata']['split_hashes'] != hashes:
        raise ValueError('RuBERT: другие обучающие данные')
    if (rubert_manifest['metadata'] != rubert_report['metadata']
            or rubert_manifest['best_epoch'] != rubert_report['best_epoch']
            or rubert_manifest['model_hashes'] != rubert_report['model_hashes']
            or rubert_manifest['best_validation'] != rubert_report['best']):
        raise ValueError('Манифест RuBERT не соответствует отчёту Validation')
