import pytest
import torch
from src.rubert_schedule import warmup_steps, lr_multiplier, make_scheduler


def test_warmup_and_decay():
    assert warmup_steps(2625) == 263
    assert [lr_multiplier(i, 4, 2) for i in range(5)] == [0,.5,1,.5,0]


def test_invalid_schedule():
    with pytest.raises(ValueError):
        warmup_steps(0)
    with pytest.raises(ValueError):
        lr_multiplier(0, 5, 5)


def test_scheduler_after_optimizer():
    p = torch.nn.Parameter(torch.tensor(1.))
    opt = torch.optim.SGD([p], lr=.1)
    scheduler = make_scheduler(opt, 4, 2)
    assert opt.param_groups[0]['lr'] == 0
    for expected in [.05,.1,.05,0]:
        opt.step(); scheduler.step()
        assert opt.param_groups[0]['lr'] == pytest.approx(expected)
