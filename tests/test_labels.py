import pytest

from src.labels import (
    LABEL_KEYS,
    LABEL_NAMES,
    NORMAL_LABEL,
    SUSPICIOUS_LABEL,
    get_label_name,
)


def test_label_values():
    assert NORMAL_LABEL == 0
    assert SUSPICIOUS_LABEL == 1


def test_normal_label_name():
    assert get_label_name(0) == "Обычная активность"


def test_suspicious_label_name():
    assert get_label_name(1) == "Подозрительная активность"


def test_label_mapping():
    assert set(LABEL_NAMES) == {0, 1}
    assert set(LABEL_KEYS) == {0, 1}


def test_invalid_label():
    with pytest.raises(ValueError):
        get_label_name(2)
