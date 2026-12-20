import streamlit as st

from src.predict import MAX_INPUT_CHARS, predict_text
from src.preprocessing import clean_text
from src.rubert_predict import predict_rubert
from src.text_features import extract_text_features
from src.ui_common import choose_model, footer, get_model, model_signature, setup_page

setup_page('Анализ текста')
selected = choose_model('single_model')
with st.form('single_analysis'):
    text=st.text_area('Текст публикации',height=200,max_chars=MAX_INPUT_CHARS)
    submit=st.form_submit_button('Анализировать',type='primary')
if submit:
    st.session_state.pop('single_result',None)
    try:
        if not clean_text(text):
            raise ValueError('Введите непустой текст')
        signature=model_signature(selected)
        with st.spinner('Загрузка модели и классификация...'):
            resource=get_model(selected,signature)
            result=predict_text(text,resource) if selected=='baseline' else predict_rubert(text,resource)
        st.session_state['single_result']=(selected,text,signature,result)
    except (OSError,ValueError,RuntimeError,ImportError,TypeError) as e:
        st.error(f'Не удалось выполнить анализ: {e}')
saved=st.session_state.get('single_result')
if saved and saved[:2]==(selected,text):
    try:
        current=model_signature(selected)==saved[2]
    except (OSError,ValueError):
        current=False
    if current:
        result=saved[3]
        (st.warning if result['label']==1 else st.success)(result['label_name'])
        score=result['suspicious_probability']
        st.metric('Оценка подозрительного класса',f'{score:.2%}')
        st.progress(float(score))
        if result.get('truncated'):
            st.warning(f"Текст обрезан: {result['token_count']} токенов, лимит {result['max_length']}.")
        with st.expander('Статистические признаки текста'):
            features=extract_text_features(clean_text(text))
            for col,(label,key) in zip(st.columns(3), [('Символы','char_count'),('Слова','word_count'),('Восклицания','exclamation_count')]):
                col.metric(label,features[key])
            st.write(f"Доля повторных слов: {features['repeated_word_ratio']:.2%}")
            st.caption('Статистика для пользователя, не объяснение решения нейросети.')
    else:
        st.warning('Файлы модели изменились. Выполните анализ повторно.')
footer()
