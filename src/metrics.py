"""Общие показатели бинарной классификации; положительный класс является подозрительным (1)."""
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import TARGET_ACCURACY, TARGET_F1, TARGET_PRECISION, TARGET_RECALL
from src.labels import NORMAL_LABEL, SUSPICIOUS_LABEL

TARGETS = {'accuracy': TARGET_ACCURACY, 'precision': TARGET_PRECISION,
           'recall': TARGET_RECALL, 'f1': TARGET_F1}


def calculate_metrics(y_true, y_pred):
    options = {'pos_label': SUSPICIOUS_LABEL, 'zero_division': 0}
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, **options)),
        'recall': float(recall_score(y_true, y_pred, **options)),
        'f1': float(f1_score(y_true, y_pred, **options)),
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=[NORMAL_LABEL, SUSPICIOUS_LABEL]).tolist(),
    }


def target_checks(metrics):
    return {key: metrics[key] >= value for key, value in TARGETS.items()}
