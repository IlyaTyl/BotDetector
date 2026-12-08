from types import SimpleNamespace

import torch
from torch import nn

from src.rubert_model import configure_cpu, parameter_counts
from src.rubert_training import evaluate_epoch, make_optimizer, train_epoch


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(2, 2)

    def forward(self, input_ids, labels):
        logits = self.classifier(input_ids.float())
        return SimpleNamespace(logits=logits, loss=nn.functional.cross_entropy(logits, labels))


def test_cpu_optimizer_updates_weights():
    configure_cpu(1)
    model = TinyClassifier()
    before = model.classifier.weight.detach().clone()
    loader = [{'input_ids':torch.tensor([[1,0],[0,1]]), 'labels':torch.tensor([0,1])}]
    result = train_epoch(model, loader, make_optimizer(model, .01))
    assert result['rows'] == 2 and result['loss'] > 0
    assert not torch.equal(before, model.classifier.weight)
    assert parameter_counts(model) == {'total':6,'trainable':6}
    assert model.classifier.weight.device.type == 'cpu'


def test_validation_does_not_change_weights():
    model = TinyClassifier()
    before = model.classifier.weight.detach().clone()
    result = evaluate_epoch(model, [{'input_ids':torch.tensor([[1,0],[0,1]]), 'labels':torch.tensor([0,1])}])
    assert result['rows'] == 2 and 0 <= result['f1'] <= 1
    assert sum(map(sum, result['confusion_matrix'])) == 2
    assert not model.training and torch.equal(before, model.classifier.weight)
