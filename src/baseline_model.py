"""Разреженный базовый уровень процессора с поддержкой word и дополнительными функциями TF-IDF для символов."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.config import RANDOM_SEED
from src.preprocessing import clean_text


def clean_texts(texts):
    return [clean_text(text) for text in texts]


def build_baseline(c: float = 1.0, feature_mode: str = 'hybrid') -> Pipeline:
    if feature_mode not in ('word', 'hybrid'):
        raise ValueError('Неизвестный режим векторизации')
    word = TfidfVectorizer(ngram_range=(1, 2), max_features=20_000,
                           min_df=2, sublinear_tf=True, lowercase=True)
    features = [('word', word)]
    if feature_mode == 'hybrid':
        char = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), max_features=30_000,
                               min_df=2, sublinear_tf=True, lowercase=False)
        features.append(('char', char))
    return Pipeline([
        ('clean', FunctionTransformer(clean_texts, validate=False)),
        ('features', FeatureUnion(features, n_jobs=1)),
        ('classifier', LogisticRegression(C=c, solver='liblinear', max_iter=1000,
                                          random_state=RANDOM_SEED)),
    ])
