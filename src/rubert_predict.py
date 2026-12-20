"""Вывод с использованием экспортированного RuBERT без какой-либо сети или состояния обучения."""
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

from src.config import INFERENCE_CPU_THREADS, RUBERT_MODEL_DIR
from src.labels import LABEL_KEYS, SUSPICIOUS_LABEL, get_label_name
from src.predict import MAX_INPUT_CHARS
from src.preprocessing import clean_text
from src.rubert_artifacts import verify_artifacts


@dataclass
class RubertRuntime:
    tokenizer: Any
    model: Any
    max_length: int
    lock: Any = field(default_factory=Lock, repr=False)


def load_rubert(directory=RUBERT_MODEL_DIR, threads=INFERENCE_CPU_THREADS):
    directory = Path(directory)
    manifest = verify_artifacts(directory)
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    if threads < 1:
        raise ValueError('Количество потоков должно быть положительным')
    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True,
                                               trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False,
        use_safetensors=True).to('cpu')
    if model.config.num_labels != 2 or model.config.id2label != LABEL_KEYS:
        raise ValueError('Конфигурация классов RuBERT не соответствует проекту')
    model.eval()
    model.requires_grad_(False)
    return RubertRuntime(tokenizer, model, manifest['metadata']['settings']['max_length'])


def predict_rubert(text: str, runtime: RubertRuntime) -> dict:
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError('Введите непустой текст публикации')
    if len(text) > MAX_INPUT_CHARS:
        raise ValueError(f'Текст не должен превышать {MAX_INPUT_CHARS} символов')
    import torch
    # Lock protects the shared resource if more than one Streamlit session uses it.
    with runtime.lock, torch.inference_mode():
        ids = runtime.tokenizer(cleaned, truncation=False, verbose=False)['input_ids']
        original_length = len(ids)
        batch = runtime.tokenizer(cleaned, truncation=True, max_length=runtime.max_length,
                                  return_tensors='pt')
        scores = torch.softmax(runtime.model(**batch).logits, dim=-1)[0]
        if scores.shape != (2,) or not torch.isfinite(scores).all():
            raise ValueError('Модель вернула некорректные оценки классов')
        label = int(scores.argmax().item())
    return {'label': label, 'label_name': get_label_name(label),
            'suspicious_probability': float(scores[SUSPICIOUS_LABEL].item()),
            'truncated': original_length > runtime.max_length,
            'token_count': original_length, 'max_length': runtime.max_length}
