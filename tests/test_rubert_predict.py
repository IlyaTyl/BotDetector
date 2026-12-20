import sys
from types import SimpleNamespace

import pytest
import torch

from src.labels import LABEL_KEYS
from src.predict import MAX_INPUT_CHARS
from src.rubert_predict import RubertRuntime, load_rubert, predict_rubert


class Tokenizer:
    def __call__(self, text, truncation=False, max_length=None, return_tensors=None, **kwargs):
        assert text == ' '.join(text.split())
        ids = [1]+[3]*len(text.split())+[2]
        if truncation and len(ids)>max_length:
            ids = ids[:max_length-1]+[2]
        if return_tensors == 'pt':
            return {'input_ids': torch.tensor([ids])}
        return {'input_ids': ids}

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.config = SimpleNamespace(num_labels=2, id2label=LABEL_KEYS)
        self.last_length = None
    def forward(self, input_ids):
        assert not torch.is_grad_enabled()
        assert not self.training
        assert input_ids.device.type == 'cpu'
        self.last_length = input_ids.shape[1]
        return SimpleNamespace(logits=torch.tensor([[-1., 1.]]))

def test_inference():
    runtime = RubertRuntime(Tokenizer(), Model().eval(), 64)
    result = predict_rubert('  Всем   актив! ', runtime)
    assert result['label'] == 1
    assert result['suspicious_probability'] == pytest.approx(.880797, rel=1e-5)
    assert result['token_count'] == 4 and not result['truncated']

def test_truncation():
    runtime = RubertRuntime(Tokenizer(), Model().eval(), 4)
    result = predict_rubert('один два три четыре пять', runtime)
    assert result['token_count'] == 7 and result['truncated']
    assert runtime.model.last_length == 4

@pytest.mark.parametrize('text', ['', '   ', 'x'*(MAX_INPUT_CHARS+1)])
def test_invalid_input(text):
    with pytest.raises(ValueError):
        predict_rubert(text, None)

def test_local_loading(monkeypatch, tmp_path):
    import src.rubert_predict as module
    monkeypatch.setattr(module, 'verify_artifacts', lambda directory: {'metadata': {'settings': {'max_length':64}}})
    model = Model()
    def tokenizer_loader(path, **kwargs):
        assert path == str(tmp_path) and kwargs['local_files_only'] and not kwargs['trust_remote_code']
        return Tokenizer()
    def model_loader(path, **kwargs):
        assert path == str(tmp_path) and kwargs['local_files_only'] and kwargs['use_safetensors']
        return model
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer_loader), AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=model_loader)))
    previous_threads = torch.get_num_threads()
    try:
        runtime = load_rubert(tmp_path, threads=1)
        assert runtime.max_length == 64 and not model.training and not model.weight.requires_grad
        assert next(model.parameters()).device.type == 'cpu'
    finally:
        torch.set_num_threads(previous_threads)
