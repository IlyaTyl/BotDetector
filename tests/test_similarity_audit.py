import json
import pandas as pd
import pytest
from src.similarity_audit import compare_splits, run_audit


def frame(*texts):
    return pd.DataFrame({'text': texts})


def test_identical():
    result = compare_splits(frame('Привет мир!'), frame('Привет мир!'))
    assert result['max_nearest_similarity'] == pytest.approx(1.0, abs=1e-5)
    assert result['thresholds']['0.9']['count'] == 1


def test_disjoint():
    result = compare_splits(frame('аааааааа'), frame('zzzzzzzz'))
    assert result['max_nearest_similarity'] == 0.0


def test_batch_equivalence():
    ref, query = frame('Привет мир', 'Привет всем'), frame('Привет мир', 'До встречи', 'Привет всем')
    assert compare_splits(ref, query, 1) == compare_splits(ref, query, 128)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        compare_splits(frame(), frame('текст'))
    with pytest.raises(ValueError):
        compare_splits(frame('текст'), frame('текст'), 0)


def test_report(tmp_path):
    splits = {'train': frame('Привет мир'), 'validation': frame('Привет всем'), 'test': frame('До встречи')}
    path = tmp_path / 'audit.json'
    result = run_audit(splits, path)
    assert len(result['comparisons']) == 3
    assert json.loads(path.read_text(encoding='utf-8')) == result
