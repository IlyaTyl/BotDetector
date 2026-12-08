"""Загружаем назначенную предварительно обученную модель RuBERT и настройте работу процессора."""
import os
import random

from src.config import RANDOM_SEED, RUBERT_MODEL_NAME
from src.labels import LABEL_KEYS


def configure_cpu(threads: int = 8, seed: int = RANDOM_SEED):
    import torch
    if threads < 1:
        raise ValueError('Количество потоков должно быть положительным')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    torch.set_num_threads(threads)
    random.seed(seed)
    torch.manual_seed(seed)
    return torch.device('cpu')


def load_tokenizer(local_only: bool = False):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(
        RUBERT_MODEL_NAME, do_lower_case=False, local_files_only=local_only,
        trust_remote_code=False,
    )


def load_pretrained_classifier(local_only: bool = False):
    from transformers import AutoModelForSequenceClassification
    # Вышестоящая контрольная точка - это BertModel, а не обученный классификатор ботов.
    return AutoModelForSequenceClassification.from_pretrained(
        RUBERT_MODEL_NAME, num_labels=2,
        id2label=dict(LABEL_KEYS), label2id={v: k for k, v in LABEL_KEYS.items()},
        local_files_only=local_only, trust_remote_code=False,
    ).to('cpu')


def parameter_counts(model):
    return {
        'total': sum(p.numel() for p in model.parameters()),
        'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
