import streamlit as st
import torch

st.set_page_config(page_title="BotDetector", page_icon="🛡️", layout="wide")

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
    st.subheader("Состояние системы")

    if torch.cuda.is_available():
        device = "CUDA"
    else:
        device = "CPU"

    st.write(f"Устройство: {device}")
    st.success("Окружение настроено")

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
        st.info("Модель классификации пока не обучена.")

        symbols_count = len(text)
        words_count = len(text.split())

        col1, col2 = st.columns(2)
        col1.metric("Количество символов", symbols_count)
        col2.metric("Количество слов", words_count)

        st.write(f"Выбранная модель: {model_name}")

st.divider()
st.caption("Курсовой проект | BotDetector | Python & NLP")