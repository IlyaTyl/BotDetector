import pandas as pd
import pytest
from src.generate_dataset import build_dataset
from src.preprocessing import clean_text, preprocess_dataset


def test_whitespace():
    assert clean_text('  Привет\n\t мир!  ') == 'Привет мир!'


def test_unicode():
    assert clean_text('е\u0308') == 'ё'


def test_preserve_style():
    text = 'СРОЧНО!!! Лайк за лайк 🔥 #тег https://example.org'
    assert clean_text(text) == text


def test_empty():
    assert clean_text(' \t ') == ''


def test_invalid_type():
    with pytest.raises(TypeError):
        clean_text(None)


def test_copy_and_metadata():
    df = build_dataset()
    df.loc[0, 'text'] = '  ' + df.loc[0, 'text'] + '\n'
    original = df.copy()
    cleaned = preprocess_dataset(df)
    pd.testing.assert_frame_equal(df, original)
    pd.testing.assert_frame_equal(df.drop(columns='text'), cleaned.drop(columns='text'))
    assert cleaned.loc[0, 'text'] == original.loc[0, 'text'].strip()


def test_reject_invalid_dataset():
    with pytest.raises(ValueError):
        preprocess_dataset(build_dataset().iloc[:-1])
