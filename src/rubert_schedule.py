"""Линейный прогрев и затухание, индексируемые по количеству выполненных шагов оптимизатора."""
import math

from torch.optim.lr_scheduler import LambdaLR


def warmup_steps(total_steps, ratio=0.1):
    if total_steps < 1 or not 0 <= ratio < 1:
        raise ValueError('Некорректная длина расписания')
    return min(total_steps - 1, math.ceil(total_steps * ratio))


def lr_multiplier(step, total_steps, warmup):
    if total_steps < 1 or not 0 <= warmup < total_steps or step < 0:
        raise ValueError('Некорректные параметры расписания')
    if warmup and step < warmup:
        return step / warmup
    return max(0.0, (total_steps - step) / (total_steps - warmup))


def make_scheduler(optimizer, total_steps, warmup):
    lr_multiplier(0, total_steps, warmup)
    return LambdaLR(optimizer, lambda step: lr_multiplier(step, total_steps, warmup))
