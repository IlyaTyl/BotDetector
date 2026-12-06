import pytest

from src.generate_dataset import save_dataset
from src.split_dataset import save_splits
from src.training_data import load_development_data


@pytest.fixture(scope='module')
def prepared(tmp_path_factory):
    root = tmp_path_factory.mktemp('development')
    source = root / 'raw.csv'
    save_dataset(source)
    save_splits(source, root)
    (root / 'test.csv').unlink()
    return root


def test_load_without_test_file(prepared):
    train, validation, manifest = load_development_data(prepared)
    assert (len(train), len(validation)) == (7000, 1500)
    assert not set(train.template_id) & set(validation.template_id)


def test_modified_file_rejected(prepared):
    path = prepared / 'validation.csv'
    original = path.read_bytes()
    try:
        path.write_bytes(original + b'\n')
        with pytest.raises(ValueError, match='Контрольная сумма'):
            load_development_data(prepared)
    finally:
        path.write_bytes(original)
