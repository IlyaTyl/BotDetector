import pytest

from src.metrics import calculate_metrics, target_checks


def test_perfect_metrics():
    m = calculate_metrics([0, 1], [0, 1])
    assert m['confusion_matrix'] == [[1, 0], [0, 1]]
    assert all(target_checks(m).values())


def test_metrics_positive_class():
    m = calculate_metrics([0, 0, 1, 1, 1], [0, 1, 1, 0, 0])
    assert m['accuracy'] == pytest.approx(.4)
    assert m['precision'] == pytest.approx(.5)
    assert m['recall'] == pytest.approx(1/3)
    assert m['f1'] == pytest.approx(.4)
    assert m['confusion_matrix'] == [[1, 1], [2, 1]]


def test_no_positive_predictions():
    m = calculate_metrics([0, 1], [0, 0])
    assert m['precision'] == m['recall'] == m['f1'] == 0
