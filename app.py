"""Запускать из корня проекта через python -m streamlit run app.py."""
import streamlit as st

st.set_page_config(page_title="BotDetector", page_icon="🛡️", layout="wide")
if not hasattr(st, "navigation") or not hasattr(st, "Page"):
    st.error("Для навигации обновите Streamlit до версии с поддержкой st.Page и st.navigation.")
    st.stop()

st.sidebar.title("🛡️ BotDetector")
page = st.navigation([
    st.Page("pages/0_Анализ_текста.py", title="Анализ текста", default=True),
    st.Page("pages/1_Пакетный_анализ.py", title="Пакетный анализ", url_path="batch"),
    st.Page("pages/2_Сравнение_моделей.py", title="Сравнение моделей", url_path="comparison"),
    st.Page("pages/3_Набор_данных.py", title="Набор данных", url_path="dataset"),
])
page.run()
