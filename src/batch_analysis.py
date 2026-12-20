import csv
import io
import math
from itertools import islice

import pandas as pd

from src.labels import LABEL_NAMES
from src.predict import MAX_INPUT_CHARS
from src.preprocessing import clean_text

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_ROWS = 1000
MAX_BATCH_SIZE = 4


def read_csv_upload(data: bytes, delimiter=',') -> pd.DataFrame:
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise ValueError('CSV должен быть непустым и не больше 5 МиБ')
    if delimiter not in (',', ';'):
        raise ValueError('Неподдерживаемый разделитель')
    try:
        text = data.decode('utf-8-sig')
    except UnicodeDecodeError as e:
        raise ValueError('Сохраните CSV в кодировке UTF-8') from e
    try:
        reader = csv.reader(io.StringIO(text, newline=''), delimiter=delimiter, strict=True)
        header = next(reader, [])
        if not header or len(header) != len(set(header)) or 'text' not in header:
            raise ValueError('Нужен уникальный столбец text; проверьте разделитель')
        rows = list(islice(reader, MAX_ROWS + 1))
        if not rows or len(rows) > MAX_ROWS:
            raise ValueError(f'Допустимо от 1 до {MAX_ROWS} строк')
        if any(len(row) != len(header) for row in rows):
            raise ValueError('Число полей в строке не соответствует заголовку')
    except csv.Error as e:
        raise ValueError('Некорректный CSV: ' + str(e)) from e
    # Only the required text field is retained; external identifiers are not trusted.
    return pd.DataFrame({'row': range(1, len(rows)+1), 'text': [r[header.index('text')] for r in rows]})


def analyze_batch(frame, model_name, resource, progress=None):
    if model_name not in ('baseline', 'rubert'):
        raise ValueError('Неизвестная модель')
    if len(frame) > MAX_ROWS or not {'row','text'} <= set(frame.columns):
        raise ValueError('Некорректный набор публикаций')
    records = []
    valid = []
    for row in frame.itertuples(index=False):
        record = {'row': row.row, 'text': row.text, 'model': model_name,
                  'label': None, 'label_name': '', 'suspicious_probability': None,
                  'truncated': None, 'status': 'ok', 'error': ''}
        records.append(record)
        if not isinstance(row.text, str) or not clean_text(row.text):
            record.update(status='error', error='Пустой текст')
        elif len(row.text) > MAX_INPUT_CHARS:
            record.update(status='error', error=f'Более {MAX_INPUT_CHARS} символов')
        else:
            valid.append((record, clean_text(row.text)))
    if progress:
        progress(len(records)-len(valid), len(records))
    for i in range(0, len(valid), MAX_BATCH_SIZE):
        part = valid[i:i+MAX_BATCH_SIZE]
        texts = [t for _, t in part]
        if model_name == 'baseline':
            classes = list(resource.classes_)
            if classes != [0,1]:
                raise ValueError('Некорректные классы baseline')
            probs = resource.predict_proba(texts)
            labels = [int(p[1] > p[0]) for p in probs]
            values = [(int(y), float(p[1]), None) for y,p in zip(labels,probs)]
        else:
            import torch
            with resource.lock, torch.inference_mode():
                ids = resource.tokenizer(texts, truncation=False, padding=False, verbose=False)['input_ids']
                batch = resource.tokenizer(texts, truncation=True, max_length=resource.max_length,
                                           padding=True, return_tensors='pt')
                logits = resource.model(**batch).logits
                if logits.shape != (len(texts),2) or not torch.isfinite(logits).all():
                    raise ValueError('Некорректные логиты RuBERT')
                scores = torch.softmax(logits, dim=-1)[:,1].tolist()
                labels = logits.argmax(dim=-1).tolist()
                values = [(y,p,len(tokens)>resource.max_length) for y,p,tokens in zip(labels,scores,ids)]
        if len(values) != len(part):
            raise ValueError('Число предсказаний не совпадает с размером пакета')
        for (record,_), (label,score,truncated) in zip(part,values):
            if label not in LABEL_NAMES or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError('Некорректное предсказание')
            record.update(label=label,label_name=LABEL_NAMES[label],suspicious_probability=score,truncated=truncated)
        if progress:
            progress(len(records)-len(valid)+i+len(part),len(records))
    return pd.DataFrame(records)


def export_csv(frame):
    """Protect spreadsheet readers from formula injection in external strings."""
    def escape(value):
        if isinstance(value,str) and (value.lstrip().startswith(('=', '+', '-', '@')) or value.startswith(('\t','\r','\n'))):
            return "'" + value
        return value
    safe = frame.copy()
    for col in safe.columns:
        safe[col] = safe[col].map(escape)
    return safe.to_csv(index=False).encode('utf-8-sig')
