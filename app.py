import json
from pathlib import Path

import streamlit as st

from src.config import (
    BASELINE_MODEL_PATH,
    DATASET_SIZE,
    DEVICE,
    REPORTS_DIR,
    RUBERT_MODEL_NAME,
)
from src.labels import LABEL_NAMES
from src.predict import MAX_INPUT_CHARS, load_baseline, predict_text

st.set_page_config(page_title='BotDetector', page_icon='🛡️', layout='wide')


@st.cache_resource(max_entries=1)
def get_baseline(path: str, modified_ns: int):
    return load_baseline(Path(path))


st.title('🛡️ BotDetector')
st.markdown('### Интеллектуальная система обнаружения накрученной активности и ботов')
with st.sidebar:
    st.header('Настройки')
    selected = st.selectbox('Модель классификации', ['TF-IDF + Logistic Regression', 'RuBERT'])
    st.divider()
    st.write(f'Устройство: {DEVICE.upper()}')
    st.write(f'Объём датасета: {DATASET_SIZE:,}'.replace(',', ' '))
    st.caption(f'Основная модель: {RUBERT_MODEL_NAME}')
    for label, name in LABEL_NAMES.items():
        st.write(f'{label} — {name}')
    if BASELINE_MODEL_PATH.is_file():
        st.success('Baseline доступен')
    else:
        st.warning('Baseline ещё не обучен')
    st.caption('RuBERT будет подключён на следующем этапе.')

st.divider()
st.subheader('Анализ текстовой публикации')
text = st.text_area('Текст публикации', height=200, max_chars=MAX_INPUT_CHARS,
                    placeholder='Введите текст для анализа...')
if st.button('Анализировать', type='primary'):
    if not text.strip():
        st.warning('Введите текст публикации.')
    elif selected == 'RuBERT':
        st.info('RuBERT пока не обучен. Выбери TF-IDF + Logistic Regression.')
    else:
        try:
            model = get_baseline(str(BASELINE_MODEL_PATH), BASELINE_MODEL_PATH.stat().st_mtime_ns)
            result = predict_text(text, model)
        except FileNotFoundError:
            st.error('Модель отсутствует. Выполни python -m src.train_baseline в терминале.')
        except (ValueError, OSError, ImportError) as error:
            st.error(f'Не удалось выполнить классификацию: {error}')
        else:
            if result['label'] == 1:
                st.warning(result['label_name'])
            else:
                st.success(result['label_name'])
            score = result['suspicious_probability']
            st.metric('Оценка подозрительного класса', f'{score:.1%}')
            st.progress(score)
            st.caption('Оценка модели на синтетических данных; не доказательство того, что автор — бот.')

report = REPORTS_DIR / 'baseline_validation.json'
if report.is_file():
    with st.expander('Качество baseline на валидационной выборке'):
        try:
            metrics = json.loads(report.read_text(encoding='utf-8'))['best']
            for col, key in zip(st.columns(4), ('accuracy', 'precision', 'recall', 'f1')):
                col.metric(key.upper(), f'{metrics[key]:.2%}')
            st.caption('Validation использована для подбора параметров. Это не итоговая оценка на Test.')
        except (OSError, ValueError, KeyError):
            st.warning('Не удалось прочитать отчёт валидации.')

st.divider()
st.caption('Курсовой проект | BotDetector | Python & NLP')
