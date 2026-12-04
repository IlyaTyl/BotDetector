import pandas as pd
import pytest

from src.config import DATASET_SIZE
from src.dataset_validator import normalize_for_duplicate_check, validate_dataset
from src.generate_dataset import build_dataset, save_dataset


@pytest.fixture(scope="module")
def dataset():
    return build_dataset()

#Объём и баланс классов
def test_dataset_size_and_balance(dataset):
    assert len(dataset) == DATASET_SIZE
    assert dataset["label"].value_counts().to_dict() == {0: 5000, 1: 5000}

#Уникальность текстов
def test_unique_texts(dataset):
    assert dataset["text"].map(normalize_for_duplicate_check).is_unique

#Баланс семейств шаблонов
def test_template_group_balance(dataset):
    counts = dataset.groupby(["template_id", "label"]).size()
    assert len(counts) == 40
    assert counts.eq(250).all()

#Одинаковые данные при одинаковом seed
def test_reproducibility(dataset):
    pd.testing.assert_frame_equal(dataset, build_dataset())

#Изменение данных при другом seed
def test_different_seed(dataset):
    assert not dataset.equals(build_dataset(seed=43))

#Сохранение и повторное чтение CSV
def test_csv_roundtrip(tmp_path, dataset):
    path = tmp_path / "dataset.csv"
    save_dataset(path)
    restored = pd.read_csv(path, encoding="utf-8-sig")
    validate_dataset(restored)
    pd.testing.assert_frame_equal(restored, dataset)
