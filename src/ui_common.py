"""Shared Streamlit components; model loading is lazy and cached across pages."""
from pathlib import Path

import streamlit as st

from src.config import BASELINE_MODEL_PATH, INFERENCE_CPU_THREADS, RUBERT_MODEL_DIR
from src.predict import load_baseline
from src.rubert_artifacts import artifact_signature
from src.rubert_predict import load_rubert

MODELS={'baseline':'TF-IDF + Logistic Regression','rubert':'RuBERT'}
DISCLAIMER='Оценка отражает текстовые признаки на основе синтетических данных и не доказывает, что автор — бот.'

@st.cache_resource(max_entries=1)
def get_baseline(path, signature):
    return load_baseline(Path(path))

@st.cache_resource(max_entries=1)
def get_rubert(path, signature, threads):
    return load_rubert(Path(path),threads)


def model_signature(name):
    if name=='baseline':
        stat=BASELINE_MODEL_PATH.stat()
        return (stat.st_size, stat.st_mtime_ns)
    if name=='rubert':
        return artifact_signature(RUBERT_MODEL_DIR)
    raise ValueError('Неизвестная модель')


def get_model(name, signature):
    if name=='baseline':
        return get_baseline(str(BASELINE_MODEL_PATH),signature)
    if name=='rubert':
        return get_rubert(str(RUBERT_MODEL_DIR),signature,INFERENCE_CPU_THREADS)
    raise ValueError('Неизвестная модель')


def setup_page(title):
    st.set_page_config(page_title=f'{title} | BotDetector',page_icon='🛡️',layout='wide')
    with st.sidebar:
        st.caption('BotDetector · CPU-only')
        st.write('Baseline: '+('файл найден' if BASELINE_MODEL_PATH.is_file() else 'нет файла'))
        st.write('RuBERT: '+('манифест найден' if (RUBERT_MODEL_DIR/'training_metadata.json').is_file() else 'нет манифеста'))
        st.caption('Целостность RuBERT проверяется при загрузке.')
        if st.button('Выгрузить RuBERT из кеша',key='unload_rubert'):
            get_rubert.clear()
            st.info('Кеш очищен. Для полного освобождения памяти может понадобиться перезапуск.')
    st.title(title)
    st.caption('BotDetector · обнаружение текстовых паттернов накрученной активности')


def choose_model(key):
    return st.selectbox('Модель классификации',list(MODELS),format_func=MODELS.get,key=key)


def footer():
    st.divider()
    st.caption(DISCLAIMER)
