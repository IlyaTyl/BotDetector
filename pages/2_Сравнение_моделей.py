import streamlit as st

from src.config import FIGURES_DIR, REPORTS_DIR
from src.metrics import TARGETS
from src.ui_common import footer, setup_page
from src.ui_reports import load_comparison

setup_page('Сравнение моделей')
try:
    data, table, path=load_comparison()
    st.caption(f'Отчёт: {path.name} · Test · 1500 публикаций. Сохранённые результаты, не текущий запуск.')
    if (REPORTS_DIR/'test_evaluation'/'metrics.json').exists() and (REPORTS_DIR/'metrics.json').exists():
        st.caption('При наличии двух форматов отчётов используется reports/test_evaluation/metrics.json.')
    st.dataframe(table.set_index('model')[['accuracy','precision','recall','f1','roc_auc']].style.format('{:.2%}'))
    st.bar_chart(table.set_index('model')[['accuracy','precision','recall','f1','roc_auc']].T)
    st.subheader('Выполнение целевых показателей')
    checks=table.set_index('model')[list(TARGETS)].copy()
    for k,target in TARGETS.items():
        checks[k]=checks[k].map(lambda v:'Да' if v>=target else 'Нет')  # noqa: B023
    st.dataframe(checks)
    st.subheader('Производительность пакетного анализа')
    st.dataframe(table.set_index('model')[['load_seconds','seconds','ms_per_text','texts_per_second']].style.format('{:.3f}'))
    st.caption('Скорость относится к сохранённому эксперименту на CPU, не к текущему компьютеру.')
    figs=path.parent/'figures' if path.parent.name=='test_evaluation' else FIGURES_DIR
    st.subheader('Матрицы ошибок')
    for col,name in zip(st.columns(2),['baseline','rubert']):
        p=figs/f'{name}_test_confusion.png'
        if p.is_file(): col.image(str(p))
        else: col.write(name); col.table(data['models'][name]['confusion_matrix'])
    for filename in ['test_roc.png','test_metrics.png','test_speed.png','test_model_comparison.png','test_inference_time.png']:
        p=figs/filename
        if p.is_file(): st.image(str(p))
except (OSError,ValueError,TypeError) as e:
    st.warning(str(e))
footer()
