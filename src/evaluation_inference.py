"""Вычисления на CPU с ограниченной выборкой, сохранением порядка входных данных."""
import time

import numpy as np

from src.preprocessing import clean_text


def baseline_predictions(model, texts, batch_size=4):
    if batch_size < 1:
        raise ValueError('batch_size должен быть положительным')
    classes = list(model.classes_)
    if classes != [0, 1]:
        raise ValueError('Некорректные классы baseline')
    labels, scores = [], []
    start = time.perf_counter()
    for i in range(0,len(texts),batch_size):
        p = model.predict_proba(texts[i:i+batch_size])
        labels.extend(np.argmax(p, axis=1)); scores.extend(p[:,1])
    return labels, scores, time.perf_counter()-start, None


def rubert_predictions(runtime, texts, batch_size=4):
    import torch
    if batch_size < 1:
        raise ValueError('batch_size должен быть положительным')
    labels, scores, truncated = [], [], 0
    start = time.perf_counter()
    with runtime.lock, torch.inference_mode():
        for i in range(0,len(texts),batch_size):
            part = [clean_text(t) for t in texts[i:i+batch_size]]
            ids = runtime.tokenizer(part, truncation=False, padding=False, verbose=False)['input_ids']
            truncated += sum(len(x)>runtime.max_length for x in ids)
            batch = runtime.tokenizer(part, truncation=True, max_length=runtime.max_length, padding=True, return_tensors='pt')
            logits = runtime.model(**batch).logits
            if logits.shape != (len(part),2) or not torch.isfinite(logits).all():
                raise ValueError('Некорректные логиты RuBERT')
            labels.extend(logits.argmax(dim=-1).tolist())
            scores.extend(torch.softmax(logits, dim=-1)[:,1].tolist())
    return labels, scores, time.perf_counter()-start, truncated
