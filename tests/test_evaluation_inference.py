from threading import Lock
from types import SimpleNamespace

import numpy as np
import torch

from src.evaluation_inference import baseline_predictions, rubert_predictions


class Baseline:
    classes_=[0,1]
    def predict_proba(self,texts):
        return np.array([[.2,.8] if t=='yes' else [.8,.2] for t in texts])


def test_baseline_batches():
    y,p,t,n=baseline_predictions(Baseline(),['yes','no','yes'],2)
    assert y==[1,0,1] and np.allclose(p,[.8,.2,.8]) and n is None


class Tokenizer:
    def __call__(self,texts,**kw):
        ids=[[1,2,3] if t=='yes' else [1,2] for t in texts]
        if kw.get('return_tensors'): return {'input_ids':torch.tensor([[len(i)] for i in ids])}
        return {'input_ids':ids}


class Model:
    def __call__(self,input_ids):
        assert torch.is_inference_mode_enabled()
        x=input_ids[:,0].float()-2.5
        return SimpleNamespace(logits=torch.stack([-x,x],dim=1))


def test_rubert_batches():
    runtime=SimpleNamespace(tokenizer=Tokenizer(),model=Model(),max_length=2,lock=Lock())
    y,p,t,n=rubert_predictions(runtime,['yes','no','yes'],2)
    assert y==[1,0,1] and n==2
