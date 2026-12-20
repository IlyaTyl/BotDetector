from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    DATASET_PATH,
    FIGURES_DIR,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
    VALIDATION_DATA_PATH,
)
from src.labels import LABEL_NAMES
from src.ui_charts import paired_chart
from src.ui_common import footer, setup_page

setup_page('Набор данных')
paths={'Исходный датасет':DATASET_PATH,'Train':TRAIN_DATA_PATH,'Validation':VALIDATION_DATA_PATH,'Test':TEST_DATA_PATH}
@st.cache_data(max_entries=4)
def read_frame(path, signature):
    frame=pd.read_csv(path,encoding='utf-8-sig',keep_default_na=False)
    if not {'id','text','label','category','template_id'} <= set(frame.columns) or not frame.label.isin([0,1]).all():
        raise ValueError('Некорректный датасет')
    return frame

choice=st.selectbox('Выборка',list(paths))
try:
    path=Path(paths[choice]); frame=read_frame(str(path),(path.stat().st_size,path.stat().st_mtime_ns))
    for col,label,n in zip(st.columns(3),['Публикации','Обычные','Подозрительные'],[len(frame),int((frame.label==0).sum()),int((frame.label==1).sum())]):
        col.metric(label,n)
    counts = pd.crosstab(frame.category, frame.label).rename(columns=LABEL_NAMES)
    st.pyplot(paired_chart(counts, percentages=False))
    cats=st.multiselect('Тематики',sorted(frame.category.unique()),default=sorted(frame.category.unique()))
    labels=st.multiselect('Классы',[0,1],default=[0,1],format_func=LABEL_NAMES.get)
    query=st.text_input('Поиск по тексту')
    part=frame[frame.category.isin(cats)&frame.label.isin(labels)&frame.text.str.contains(query,case=False,regex=False,na=False)]
    st.caption(f'Найдено: {len(part)}')
    page_size=100; pages=max(1,(len(part)+page_size-1)//page_size)
    page=st.selectbox('Страница',range(1,pages+1))
    st.dataframe(part.iloc[(page-1)*page_size:page*page_size],hide_index=True)
    with st.expander('Графики разведочного анализа (Train)'):
        for name in ['class_distribution','category_distribution','text_length_distribution','word_count_distribution','punctuation','style_features','top_words_0','top_words_1']:
            p=FIGURES_DIR/(name+'.png')
            if p.is_file(): st.image(str(p))
        st.caption('Графики были сформированы на обучающей выборке, независимо от выбранной выше.')
except (OSError,ValueError,TypeError) as e:
    st.warning(f'Не удалось открыть данные: {e}')
footer()
