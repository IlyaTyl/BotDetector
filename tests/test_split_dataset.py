import json
import hashlib
from itertools import combinations
import pandas as pd
import pytest
from src.generate_dataset import build_dataset, save_dataset
from src.dataset_validator import normalize_for_duplicate_check
from src.split_dataset import split_dataset, validate_splits, save_splits, load_splits


@pytest.fixture(scope='module')
def dataset():
    return build_dataset()


@pytest.fixture(scope='module')
def splits(dataset):
    return split_dataset(dataset)


def test_sizes(splits):
    assert {k: len(v) for k, v in splits.items()} == {'train': 7000, 'validation': 1500, 'test': 1500}


def test_class_balance(splits):
    for frame in splits.values():
        assert frame['label'].value_counts().to_dict() == {0: len(frame)//2, 1: len(frame)//2}


def test_group_separation(splits):
    assert [v['template_id'].nunique() for v in splits.values()] == [14, 3, 3]
    for a, b in combinations(splits.values(), 2):
        assert set(a['template_id']).isdisjoint(b['template_id'])


def test_no_duplicate_text_or_id(splits):
    for a, b in combinations(splits.values(), 2):
        assert set(a['id']).isdisjoint(b['id'])
        assert set(a['text'].map(normalize_for_duplicate_check)).isdisjoint(b['text'].map(normalize_for_duplicate_check))


def test_complete_coverage(dataset, splits):
    assert set(pd.concat(splits.values())['id']) == set(dataset['id'])


def test_reproducibility(dataset, splits):
    for k, part in split_dataset(dataset).items():
        pd.testing.assert_frame_equal(part, splits[k])


def test_reject_cross_group(splits):
    broken = {k: v.copy() for k, v in splits.items()}
    # Swap rows from different groups but matching class; global dataset stays valid.
    a, b = broken['train'], broken['test']
    ia = a.index[a['label'] == 0][0]
    ib = b.index[b['label'] == 0][0]
    row = a.loc[ia].copy()
    a.loc[ia] = b.loc[ib]
    b.loc[ib] = row
    with pytest.raises(ValueError, match='пересечение'):
        validate_splits(broken)


def test_csv_manifest_roundtrip(tmp_path):
    source = tmp_path / 'raw.csv'
    save_dataset(source)
    out = tmp_path / 'processed'
    splits = save_splits(source, out)
    restored = load_splits(out)
    manifest = json.loads((out / 'split_manifest.json').read_text(encoding='utf-8'))
    assert manifest['source_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
    for name in splits:
        pd.testing.assert_frame_equal(splits[name], restored[name])
        assert manifest['splits'][name]['sha256'] == hashlib.sha256((out / f'{name}.csv').read_bytes()).hexdigest()
