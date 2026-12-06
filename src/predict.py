"""CPU inference for the local trusted baseline artifact."""
from pathlib import Path

from src.config import BASELINE_MODEL_PATH
from src.labels import SUSPICIOUS_LABEL, get_label_name
from src.preprocessing import clean_text

MAX_INPUT_CHARS = 10_000


def load_baseline(path=BASELINE_MODEL_PATH):
    import joblib
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError('Модель не найдена. Выполни python -m src.train_baseline')
    # joblib is pickle-based: load only trusted locally generated artifacts.
    return joblib.load(path)


def predict_text(text: str, model=None) -> dict:
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError('Введите непустой текст публикации')
    if len(text) > MAX_INPUT_CHARS:
        raise ValueError(f'Текст не должен превышать {MAX_INPUT_CHARS} символов')
    if model is None:
        model = load_baseline()
    classes = list(model.classes_)
    scores = model.predict_proba([cleaned])[0]
    label = int(model.predict([cleaned])[0])
    return {'label': label, 'label_name': get_label_name(label),
            'suspicious_probability': float(scores[classes.index(SUSPICIOUS_LABEL)])}
