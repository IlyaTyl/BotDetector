import pytest

from src.dataset_validator import validate_dataset
from src.generate_dataset import build_dataset


@pytest.fixture(scope="module")
def dataset():
    return build_dataset()

#Корректный датасет
def test_valid_dataset(dataset):
    validate_dataset(dataset)

#Неверное количество публикаций
def test_reject_wrong_size(dataset):
    with pytest.raises(ValueError, match="объём"):
        validate_dataset(dataset.iloc[:-1])

#Дубликаты текстов
def test_reject_duplicates(dataset):
    invalid = dataset.copy()
    invalid.loc[1, "text"] = "  " + invalid.loc[0, "text"].upper() + "  "
    with pytest.raises(ValueError, match="дубликаты"):
        validate_dataset(invalid)

#Пустая публикация
def test_reject_empty_text(dataset):
    invalid = dataset.copy()
    invalid.loc[0, "text"] = "   "
    with pytest.raises(ValueError, match="пустые"):
        validate_dataset(invalid)

#Нарушение баланса классов
def test_reject_class_imbalance(dataset):
    invalid = dataset.copy()
    invalid.loc[0, "label"] = 1 - invalid.loc[0, "label"]
    with pytest.raises(ValueError, match="баланс классов"):
        validate_dataset(invalid)

#Неизвестный шаблон
def test_reject_unknown_template(dataset):
    invalid = dataset.copy()
    invalid.loc[0, "template_id"] = "UNKNOWN"
    with pytest.raises(ValueError, match="семейства"):
        validate_dataset(invalid)

#Нарушение баланса семейств
def test_reject_wrong_group_balance(dataset):
    invalid = dataset.copy()
    invalid.loc[0, "template_id"] = "T02" if invalid.loc[0, "template_id"] == "T01" else "T01"
    with pytest.raises(ValueError, match="баланс категорий"):
        validate_dataset(invalid)

#Отсутствие необходимого столбца
def test_reject_wrong_columns(dataset):
    with pytest.raises(ValueError, match="столбцов"):
        validate_dataset(dataset.drop(columns="category"))

#Повторяющиеся идентификаторы
def test_reject_duplicate_ids(dataset):
    invalid = dataset.copy()
    invalid.loc[1, "id"] = invalid.loc[0, "id"]
    with pytest.raises(ValueError, match="идентификаторы"):
        validate_dataset(invalid)

#Некорректная категория
def test_reject_unknown_category(dataset):
    invalid = dataset.copy()
    invalid.loc[0, "category"] = "UNKNOWN"
    with pytest.raises(ValueError, match="категории"):
        validate_dataset(invalid)
