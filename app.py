import json
from pathlib import Path

import streamlit as st

from src.config import (DEVICE, DATASET_SIZE, RUBERT_MODEL_NAME, BASELINE_MODEL_PATH,
                        RUBERT_MODEL_DIR, REPORTS_DIR, INFERENCE_CPU_THREADS)
from src.labels import LABEL_NAMES
from src.predict import MAX_INPUT_CHARS, load_baseline, predict_text
from src.rubert_artifacts import artifact_signature
from src.rubert_predict import load_rubert, predict_rubert

st.set_page_config(page_title='BotDetector', page_icon='🛡️', layout='wide')


@st.cache_resource(max_entries=1)
def get_baseline(path: str, modified_ns: int):
    return load_baseline(Path(path))


@st.cache_resource(max_entries=1)
def get_rubert(path: str, signature: tuple, threads: int):
    return load_rubert(Path(path), threads)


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
        st.success('Baseline: файл найден')
    else:
        st.warning('Baseline ещё не обучен')
    if (RUBERT_MODEL_DIR / 'training_metadata.json').is_file():
        st.success('RuBERT: манифест найден')
    else:
        st.warning('RuBERT не экспортирован')
    st.caption('Целостность RuBERT проверяется при загрузке.')
    if st.button('Выгрузить RuBERT из кеша'):
        get_rubert.clear()
        st.session_state.pop('prediction', None)
        st.info('Кеш очищен. Память процесса может освобождаться не сразу.')

st.divider()
st.subheader('Анализ текстовой публикации')
text = st.text_area('Текст публикации', height=200, max_chars=MAX_INPUT_CHARS,
                    placeholder='Введите текст для анализа...')
if st.button('Анализировать', type='primary'):
    st.session_state.pop('prediction', None)
    if not text.strip():
        st.warning('Введите текст публикации.')
    else:
        try:
            with st.spinner('Загрузка модели и классификация...'):
                if selected == 'RuBERT':
                    signature = artifact_signature(RUBERT_MODEL_DIR)
                    runtime = get_rubert(str(RUBERT_MODEL_DIR), signature, INFERENCE_CPU_THREADS)
                    result = predict_rubert(text, runtime)
                else:
                    signature = BASELINE_MODEL_PATH.stat().st_mtime_ns
                    model = get_baseline(str(BASELINE_MODEL_PATH), signature)
                    result = predict_text(text, model)
            st.session_state['prediction'] = (selected, text, result)
        except (OSError, ValueError, RuntimeError, ImportError) as error:
            st.error(f'Не удалось выполнить классификацию: {error}')

saved = st.session_state.get('prediction')
if saved and saved[:2] == (selected, text):
    result = saved[2]
    if result['label'] == 1:
        st.warning(result['label_name'])
    else:
        st.success(result['label_name'])
    score = result['suspicious_probability']
    st.metric('Оценка подозрительного класса', f'{score:.2%}')
    st.progress(score)
    if 'token_count' in result:
        st.caption(f"Токенов до обрезания: {result['token_count']}; лимит: {result['max_length']}")
        if result['truncated']:
            st.warning('Текст обрезан токенизатором. Часть публикации не учитывается моделью.')
    st.caption('Оценка модели на синтетических данных; не доказательство того, что автор — бот.')

report = REPORTS_DIR / ('rubert_validation.json' if selected == 'RuBERT' else 'baseline_validation.json')
if report.is_file():
    with st.expander(f'Качество {selected} на валидационной выборке'):
        try:
            data = json.loads(report.read_text(encoding='utf-8'))
            for col, key in zip(st.columns(4), ('accuracy', 'precision', 'recall', 'f1')):
                col.metric(key.upper(), f'{data["best"][key]:.2%}')
            if selected == 'RuBERT':
                st.caption(f'Лучшая эпоха: {data["best_epoch"]}')
            st.caption('Сохранённый отчёт эксперимента на Validation; не итоговая оценка на Test.')
        except (OSError, ValueError, KeyError, TypeError):
            st.warning('Не удалось прочитать отчёт валидации.')

st.divider()
st.caption('Курсовой проект | BotDetector | Python & NLP')
