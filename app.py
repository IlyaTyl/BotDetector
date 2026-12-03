import streamlit as st

from src.config import DATASET_SIZE, DEVICE, RUBERT_MODEL_NAME
from src.labels import LABEL_NAMES, NORMAL_LABEL, SUSPICIOUS_LABEL

st.set_page_config(page_title="BotDetector", layout="wide")

st.title("BotDetector")
st.markdown("### Интеллектуальная система обнаружения накрученной активности и ботов")
st.divider()

# Боковая панель с настройками
with st.sidebar:
    st.header("Настройки")

    model_name = st.selectbox(
        "Модель классификации",
        ["RuBERT", "TF-IDF + Logistic Regression"]
    )

    st.divider()
    st.subheader("Конфигурация системы")

    st.write(f"Устройство: {DEVICE.upper()}")

    dataset_size = f"{DATASET_SIZE:,}".replace(",", " ")
    st.write(f"Плановый объём датасета: {dataset_size}")
    st.caption(f"Основная модель: {RUBERT_MODEL_NAME}")

    st.divider()
    st.subheader("Классы классификации")

    st.write(f"{NORMAL_LABEL} — {LABEL_NAMES[NORMAL_LABEL]}")
    st.write(f"{SUSPICIOUS_LABEL} — {LABEL_NAMES[SUSPICIOUS_LABEL]}")

    st.info("Модели пока не обучены.")

# Основная часть интерфейса
st.subheader("Анализ текстовой публикации")

text = st.text_area(
    "Текст публикации",
    placeholder="Введите текст для анализа...",
    height=200
)

if st.button("Анализировать", type="primary"):
    if not text.strip():
        st.warning("Введите текст публикации.")
    else:
        st.info("Модуль классификации находится в разработке.")

        symbols_count = len(text)
        words_count = len(text.split())

        col1, col2 = st.columns(2)
        col1.metric("Количество символов", symbols_count)
        col2.metric("Количество слов", words_count)

        st.write(f"Выбранная модель: {model_name}")

st.divider()
st.caption("Курсовой проект | BotDetector | Python & NLP")