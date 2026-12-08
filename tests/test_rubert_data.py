import pandas as pd
import pytest
import torch

from src.rubert_data import RubertDataset, audit_lengths, make_loader, summarize_lengths


class FakeTokenizer:
    def __call__(self, texts, truncation=False, max_length=None, **kwargs):
        seqs = [[1]+[3]*len(t.split())+[2] for t in texts]
        if truncation:
            seqs = [x[:max_length-1]+[2] if len(x)>max_length else x for x in seqs]
        return {'input_ids': seqs, 'attention_mask': [[1]*len(s) for s in seqs]}

    def pad(self, items, **kwargs):
        length = max(len(x['input_ids']) for x in items)
        return {k: torch.tensor([x[k]+[0]*(length-len(x[k])) for x in items]) for k in items[0]}


def test_dynamic_padding_and_labels():
    frame = pd.DataFrame({'text':['Привет', 'Раз два три'], 'label':[0,1]})
    tokenizer = FakeTokenizer()
    dataset = RubertDataset(frame, tokenizer)
    batch = next(iter(make_loader(dataset, tokenizer, 2)))
    assert tuple(batch['input_ids'].shape) == (2,5)
    assert batch['attention_mask'][0].tolist() == [1,1,1,0,0]
    assert batch['labels'].tolist() == [0,1]
    assert batch['labels'].dtype == torch.long


def test_length_audit_and_truncation():
    frame = pd.DataFrame({'text':['Привет', 'Раз два три'], 'label':[0,1]})
    tokenizer = FakeTokenizer()
    stats = audit_lengths(frame, tokenizer, 4)
    assert stats['would_truncate'] == 1 and stats['max'] == 5
    assert len(RubertDataset(frame, tokenizer, 4)[1]['input_ids']) == 4


def test_length_summary():
    assert summarize_lengths([2,4,6], 4)['truncation_ratio'] == pytest.approx(1/3)


def test_empty_text_rejected():
    with pytest.raises(ValueError):
        RubertDataset(pd.DataFrame({'text':[' '], 'label':[0]}), FakeTokenizer())
