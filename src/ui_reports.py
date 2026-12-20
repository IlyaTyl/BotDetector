"""Read saved evaluation reports without running either classifier."""
import json
import math
from pathlib import Path

import pandas as pd

from src.config import REPORTS_DIR
from src.metrics import TARGETS

NAMES = {'baseline': 'TF-IDF + Logistic Regression', 'rubert': 'RuBERT'}


def load_comparison(directory=REPORTS_DIR):
    directory = Path(directory)
    candidates = [directory/'test_evaluation'/'metrics.json', directory/'metrics.json']
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError('Нет отчёта Test. Выполните python -m src.evaluate --threads 4 --batch-size 4')
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if data.get('scope') != 'test':
        raise ValueError('Отчёт не относится к Test')
    try:
        rows = []
        for name, title in NAMES.items():
            m = data['models'][name]
            row = {'model': title}
            for k in (*TARGETS,'roc_auc'):
                v = float(m[k])
                if not math.isfinite(v) or not 0 <= v <= 1:
                    raise ValueError('Некорректная метрика')
                row[k] = v
            cm = m['confusion_matrix']
            if len(cm)!=2 or any(len(r)!=2 or any(type(v) is not int or v<0 for v in r) for r in cm):
                raise ValueError('Некорректная матрица ошибок')
            count = sum(map(sum,cm))
            if count != 1500 or any(sum(r)!=750 for r in cm):
                raise ValueError('Матрица не соответствует тестовой выборке')
            sec = float(m.get('inference_seconds',m.get('seconds')))
            load = float(m.get('load_seconds',data.get('metadata',{}).get('load_seconds',{}).get(name)))
            if not math.isfinite(sec) or sec <= 0 or not math.isfinite(load) or load < 0:
                raise ValueError('Некорректное время')
            row.update(rows=count, seconds=sec, load_seconds=load, ms_per_text=1000*sec/count, texts_per_second=count/sec)
            rows.append(row)
    except (KeyError, TypeError, IndexError, AttributeError) as e:
        raise ValueError('Некорректная структура отчёта Test') from e
    return data, pd.DataFrame(rows), path
