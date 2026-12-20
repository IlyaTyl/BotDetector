"""Проверка локально экспортированного артефакта вывода перед загрузкой весов."""
import hashlib
import json
from pathlib import Path

from src.config import RUBERT_MODEL_DIR, RUBERT_MODEL_NAME


def read_manifest(directory=RUBERT_MODEL_DIR):
    directory = Path(directory)
    path = directory / 'training_metadata.json'
    if not path.is_file():
        raise FileNotFoundError('Нет экспортированной модели RuBERT: training_metadata.json')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    try:
        settings = manifest['metadata']['settings']
        limit = settings['max_length']
        hashes = manifest['model_hashes']
        required = {'config.json', 'tokenizer_config.json'}
        if (manifest['metadata']['model_name'] != RUBERT_MODEL_NAME
                or type(limit) is not int or not 2 <= limit <= 512
                or not isinstance(hashes, dict) or not required <= hashes.keys()
                or not any(n.endswith('.safetensors') for n in hashes)
                or not {'tokenizer.json', 'vocab.txt'}.intersection(hashes)
                or any(not isinstance(n, str) or Path(n).name != n or '/' in n or '\\' in n
                       or n in ('.', '..', 'training_metadata.json')
                       or not isinstance(h, str) or len(h) != 64
                       or any(c not in '0123456789abcdef' for c in h)
                       for n, h in hashes.items())):
            raise ValueError('Некорректный манифест RuBERT')
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError('Некорректный манифест RuBERT') from error
    return manifest


def artifact_signature(directory=RUBERT_MODEL_DIR):
    """Дешевый ключ кэширования; проверка хеша выполняется при фактической загрузке, а не при каждом повторном запуске."""
    directory = Path(directory)
    manifest = read_manifest(directory)
    names = sorted([*manifest['model_hashes'], 'training_metadata.json'])
    return tuple((name, (directory/name).stat().st_size, (directory/name).stat().st_mtime_ns)
                 for name in names)


def verify_artifacts(directory=RUBERT_MODEL_DIR):
    directory = Path(directory)
    manifest = read_manifest(directory)
    for name, expected in manifest['model_hashes'].items():
        digest = hashlib.sha256()
        with (directory/name).open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f'Контрольная сумма не совпадает: {name}')
    return manifest
