import pytest
from src.text_features import tokenize_words, extract_text_features, top_words, build_feature_frame
from src.generate_dataset import build_dataset


def test_tokenization():
    assert tokenize_words('ЁЖ, кто-то! 123') == ['ёж', 'кто-то']


def test_counts():
    values = extract_text_features('ДА да!?')
    assert values['char_count'] == 7
    assert values['word_count'] == 2
    assert values['exclamation_count'] == values['question_count'] == 1
    assert values['uppercase_ratio'] == pytest.approx(.5)
    assert values['repeated_word_ratio'] == pytest.approx(.5)


def test_no_words():
    values = extract_text_features('🔥123!')
    assert values['word_count'] == values['uppercase_ratio'] == values['repeated_word_ratio'] == 0


def test_top_words():
    assert top_words(['Да да', 'нет'], 1) == {'да': 2}


def test_feature_frame():
    source = build_dataset().iloc[:10]
    features = build_feature_frame(source)
    assert list(features['id']) == list(source['id'])
    assert len(features) == 10
    assert features['word_count'].gt(0).all()
