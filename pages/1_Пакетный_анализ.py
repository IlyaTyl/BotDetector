import hashlib

import streamlit as st

from src.batch_analysis import (
    MAX_ROWS,
    MAX_UPLOAD_BYTES,
    analyze_batch,
    export_csv,
    read_csv_upload,
)
from src.ui_common import choose_model, footer, get_model, model_signature, setup_page

setup_page('Пакетный анализ')
st.write(f'Загрузите UTF-8 CSV со столбцом text: до {MAX_ROWS} публикаций и {MAX_UPLOAD_BYTES//1024**2} МиБ.')
st.download_button('Скачать пример CSV', 'text\n"Сегодня посмотрел фильм."\n"Лайк за лайк!"\n'.encode('utf-8-sig'), 'example.csv','text/csv')
selected=choose_model('batch_model')
delimiter=st.radio('Разделитель',[',',';'],horizontal=True)
file=st.file_uploader('CSV-файл',type=['csv'])
if file is not None:
    try:
        if file.size > MAX_UPLOAD_BYTES:
            raise ValueError('Файл превышает 5 МиБ')
        data=file.getvalue()
        frame=read_csv_upload(data,delimiter)
        key=(selected,delimiter,hashlib.sha256(data).hexdigest())
        st.caption(f'Строк: {len(frame)}')
        st.dataframe(frame.head(10),hide_index=True)
        if st.button('Классифицировать',type='primary'):
            st.session_state.pop('batch_result',None)
            signature=model_signature(selected)
            bar=st.progress(0.0)
            with st.spinner('Классификация...'):
                result=analyze_batch(frame,selected,get_model(selected,signature),lambda done,total:bar.progress(done/total))
            st.session_state['batch_result']=(key,signature,result)
        saved=st.session_state.get('batch_result')
        if saved and saved[0]==key and saved[1]==model_signature(selected):
            result=saved[2]
            counts=[len(result),int((result.label==0).sum()),int((result.label==1).sum()),int((result.status=='error').sum())]
            for col,label,n in zip(st.columns(4),['Всего','Обычные','Подозрительные','Ошибки'],counts):
                col.metric(label,n)
            if result.truncated.eq(True).any():
                st.warning(f'Обрезано RuBERT: {int(result.truncated.eq(True).sum())} публикаций.')
            filter_by=st.selectbox('Показать',['Все','Обычные','Подозрительные','Ошибки'])
            shown={'Все':result,'Обычные':result[result.label==0],'Подозрительные':result[result.label==1],'Ошибки':result[result.status=='error']}[filter_by]
            st.dataframe(shown,hide_index=True)
            st.download_button('Скачать все результаты',export_csv(result),'batch_results.csv','text/csv')
    except (OSError,ValueError,RuntimeError,ImportError,TypeError) as e:
        st.error(f'Не удалось обработать CSV: {e}')
if st.button('Очистить результаты'):
    st.session_state.pop('batch_result',None)
    st.rerun()
footer()
