import random
import pytest
import torch
from src.rubert_checkpoint import save_checkpoint, restore_checkpoint, latest_checkpoint, read_checkpoint
from src.rubert_schedule import make_scheduler
from src.rubert_training import make_optimizer


def test_checkpoint_restores_state_and_rng(tmp_path):
    model = torch.nn.Linear(2,2)
    opt = make_optimizer(model,.01)
    sched = make_scheduler(opt, 4, 1)
    model(torch.ones(1,2)).sum().backward(); opt.step(); sched.step()
    saved = {k:v.clone() for k,v in model.state_dict().items()}
    metadata = {'run_id':'test'}
    path = save_checkpoint(tmp_path,1,model,opt,sched,metadata,[{'epoch':1}])
    expected_torch = torch.rand(3); expected_python = random.random()
    other = torch.nn.Linear(2,2); other_opt=make_optimizer(other,.01); other_sched=make_scheduler(other_opt,4,1)
    assert restore_checkpoint(path,other,other_opt,other_sched,metadata) == (1,[{'epoch':1}])
    assert all(torch.equal(other.state_dict()[k],v) for k,v in saved.items())
    assert other_sched.state_dict() == sched.state_dict()
    assert other_opt.param_groups[0]['lr'] == opt.param_groups[0]['lr']
    assert len(other_opt.state) == len(opt.state)
    assert torch.equal(torch.rand(3),expected_torch) and random.random() == expected_python
    assert latest_checkpoint(tmp_path) == path
    with pytest.raises(ValueError): read_checkpoint(path, {'run_id':'other'})
    with pytest.raises(FileExistsError): save_checkpoint(tmp_path,1,model,opt,sched,metadata,[{'epoch':1}])


def test_temporary_file_is_not_checkpoint(tmp_path):
    (tmp_path/'epoch_001.pt.tmp').touch()
    with pytest.raises(FileNotFoundError): latest_checkpoint(tmp_path)
