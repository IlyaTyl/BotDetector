"""Оценка на контрольных публикациях без подбора порога."""
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.metrics import calculate_metrics

METRICS = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']


def align(rows, result, name):
    """Проверить ответы до присоединения эталонной разметки."""
    frame = pd.DataFrame(rows)
    if (result.row.tolist() != frame.id.tolist()
            or result.text.tolist() != frame.text.tolist()
            or not result.model.eq(name).all() or not result.status.eq('ok').all()):
        raise ValueError('Нарушена привязка ответов или есть ошибки обработки')
    scores = result.suspicious_probability
    if not scores.between(0, 1).all() or not result.label.isin([0, 1]).all():
        raise ValueError('Недопустимый класс или оценка')
    frame['label'] = frame.label.astype(int)
    frame['prediction'] = result.label.to_numpy(dtype=int)
    frame['score'] = scores.to_numpy(dtype=float)
    frame['truncated'] = result.truncated.to_numpy()
    frame['model'] = name
    return frame


def summarize(frame):
    if set(frame.label) != {0, 1}:
        raise ValueError('Для ROC-AUC нужны оба класса')
    values = calculate_metrics(frame.label, frame.prediction)
    (tn, fp), (fn, tp) = values.pop('confusion_matrix')
    return dict(model=frame.model.iloc[0], n=len(frame), **values,
                roc_auc=float(roc_auc_score(frame.label, frame.score)),
                tn=tn, fp=fp, fn=fn, tp=tp,
                truncated=int(frame.truncated.eq(True).sum()))


def by_category(frame):
    return [dict(category=topic, **summarize(group))
            for topic, group in frame.groupby('category', sort=True)]
