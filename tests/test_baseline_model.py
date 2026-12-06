import numpy as np
import pytest
from scipy.sparse import issparse

from src.baseline_model import build_baseline

TEXTS = ['обычный спокойный отзыв', 'обычный спокойный текст', 'поддержка лайк лайк', 'поддержка лайк актив']
LABELS = [0, 0, 1, 1]


@pytest.mark.parametrize('mode', ['word', 'hybrid'])
def test_pipeline(mode):
    model = build_baseline(feature_mode=mode).fit(TEXTS, LABELS)
    assert model.predict(TEXTS).tolist() == LABELS
    assert issparse(model[:-1].transform(TEXTS))
    assert np.allclose(model.predict_proba(TEXTS).sum(axis=1), 1)


def test_vocabulary_fitted_only_on_train():
    model = build_baseline(feature_mode='word').fit(TEXTS, LABELS)
    vectorizer = dict(model.named_steps['features'].transformer_list)['word']
    model.predict(['уникальныйтермин'])
    assert 'уникальныйтермин' not in vectorizer.vocabulary_


def test_invalid_mode():
    with pytest.raises(ValueError):
        build_baseline(feature_mode='invalid')
