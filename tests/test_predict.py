import joblib
import pytest

from src.baseline_model import build_baseline
from src.predict import MAX_INPUT_CHARS, load_baseline, predict_text


@pytest.fixture
def model():
    return build_baseline(feature_mode='word').fit(
        ['обычный спокойный отзыв', 'обычный спокойный текст', 'поддержка лайк лайк', 'поддержка лайк актив'], [0, 0, 1, 1])


def test_prediction(model):
    result = predict_text('  поддержка лайк  ', model)
    assert result['label'] == 1
    assert result['label_name'] == 'Подозрительная активность'
    assert 0.5 < result['suspicious_probability'] <= 1


@pytest.mark.parametrize('text', ['', '   ', 'x' * (MAX_INPUT_CHARS + 1)])
def test_invalid_input(text):
    with pytest.raises(ValueError):
        predict_text(text)


def test_model_roundtrip(model, tmp_path):
    path = tmp_path / 'model.joblib'
    joblib.dump(model, path)
    assert predict_text('обычный отзыв', load_baseline(path)) == predict_text('обычный отзыв', model)


def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_baseline(tmp_path / 'missing.joblib')
