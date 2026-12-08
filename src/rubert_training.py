"""Explicit PyTorch training/evaluation steps, shared by smoke and future training."""
import math
from time import perf_counter

import torch
from src.metrics import calculate_metrics


def make_optimizer(model, learning_rate=2e-5):
    # Do not apply weight decay to biases or normalization parameters.
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim == 1 or name.endswith('.bias') else decay).append(p)
    return torch.optim.AdamW([
        {'params': decay, 'weight_decay': 0.01},
        {'params': no_decay, 'weight_decay': 0.0},
    ], lr=learning_rate, foreach=False)


def train_epoch(model, loader, optimizer, on_step=None, scheduler=None):
    model.train()
    total_loss, rows = 0.0, 0
    steps = []
    for index, batch in enumerate(loader, 1):
        started = perf_counter()
        batch = {k: v.to('cpu') for k, v in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        output = model(**batch)
        loss = output.loss
        if not math.isfinite(loss.item()):
            raise RuntimeError('Обнаружено нечисловое или бесконечное значение loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        n = len(batch['labels'])
        total_loss += loss.item() * n
        rows += n
        step = {'step': index, 'rows': n, 'loss': loss.item(), 'seconds': perf_counter()-started}
        steps.append(step)
        if on_step is not None:
            on_step(step)
    if not rows:
        raise ValueError('Пустой обучающий DataLoader')
    optimizer.zero_grad(set_to_none=True)
    return {'loss': total_loss / rows, 'rows': rows, 'steps': steps}


@torch.inference_mode()
def evaluate_epoch(model, loader):
    model.eval()
    actual, predicted = [], []
    total_loss = 0.0
    for batch in loader:
        batch = {k: v.to('cpu') for k, v in batch.items()}
        output = model(**batch)
        labels = batch['labels']
        total_loss += output.loss.item() * len(labels)
        actual.extend(labels.tolist())
        predicted.extend(output.logits.argmax(dim=-1).tolist())
    if not actual:
        raise ValueError('Пустой валидационный DataLoader')
    return {'loss': total_loss / len(actual), 'rows': len(actual),
            **calculate_metrics(actual, predicted)}
