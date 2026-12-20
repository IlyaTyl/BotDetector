"""Оценка фиксированных решений и ранжирование; настройка порогов не требуется."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from src.metrics import calculate_metrics, target_checks


def evaluate_predictions(frame, labels, scores):
    y = np.asarray(labels)
    p = np.asarray(scores, dtype=float)
    if y.shape != (len(frame),) or p.shape != y.shape or not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError('Некорректные предсказания')
    rows = frame.copy()
    rows['predicted_label'] = y
    rows['suspicious_probability'] = p
    rows['error_type'] = np.select([(rows.label == 0)&(y == 1), (rows.label == 1)&(y == 0)], ['FP','FN'], default='correct')
    metrics = calculate_metrics(rows.label, y)
    metrics['roc_auc'] = float(roc_auc_score(rows.label, p))
    fpr, tpr, _ = roc_curve(rows.label, p)
    groups = []
    for key in ('category', 'template_id'):
        for name, part in rows.groupby(key):
            m = calculate_metrics(part.label, part.predicted_label)
            groups.append({'group_type':key,'group':name,'rows':len(part), **{k:v for k,v in m.items() if k != 'confusion_matrix'}, 'fp':m['confusion_matrix'][0][1], 'fn':m['confusion_matrix'][1][0]})
    return metrics, target_checks(metrics), rows, pd.DataFrame(groups), pd.DataFrame({'fpr':fpr,'tpr':tpr})
