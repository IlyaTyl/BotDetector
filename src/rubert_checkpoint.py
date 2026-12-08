"""Контрольная точка на границе эпохи с оптимизатором, расписанием и состоянием ГСЧ."""
import os
import random
from pathlib import Path

import torch


def checkpoint_path(directory, epoch):
    return Path(directory) / f'epoch_{epoch:03d}.pt'


def save_checkpoint(directory, epoch, model, optimizer, scheduler, metadata, history):
    if epoch != len(history) or epoch < 1:
        raise ValueError('История должна содержать все завершённые эпохи')
    path = checkpoint_path(directory, epoch)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix('.pt.tmp')
    state = {
        'format_version': 1, 'epoch': epoch, 'metadata': metadata, 'history': history,
        'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(), 'torch_rng': torch.get_rng_state(),
        'python_rng': random.getstate(),
    }
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def read_checkpoint(path, metadata):
    # Используем только контрольные точки, созданные в рамках этого проекта.
    state = torch.load(Path(path), map_location='cpu', weights_only=True)
    if state['format_version'] != 1 or state['metadata'] != metadata:
        raise ValueError('Конфигурация, версии библиотек или данные не совпадают с checkpoint')
    epoch = state['epoch']
    history = state['history']
    if epoch < 1 or [r['epoch'] for r in history] != list(range(1, epoch+1)):
        raise ValueError('Некорректная история checkpoint')
    return state


def restore_checkpoint(path, model, optimizer, scheduler, metadata):
    # Scheduler is constructed before loading the optimizer state.
    state = read_checkpoint(path, metadata)
    model.load_state_dict(state['model'], strict=True)
    scheduler.load_state_dict(state['scheduler'])
    optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_rng'])
    random.setstate(state['python_rng'])
    return state['epoch'], state['history']


def latest_checkpoint(directory):
    paths = sorted(Path(directory).glob('epoch_*.pt'))
    if not paths:
        raise FileNotFoundError('Нет завершённых эпох для восстановления')
    return paths[-1]
