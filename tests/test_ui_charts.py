import pandas as pd
from src.ui_charts import paired_chart, METRICS


def test_independent_percentages():
    table = pd.DataFrame({"model":["TF-IDF + Logistic Regression","RuBERT"],
                          **{k:[1.,.8] for k in METRICS}})
    ax = paired_chart(table, percentages=True).axes[0]
    assert ax.get_xlim() == (0,1)
    assert len(ax.patches) == 10
    assert all(p.get_x() == 0 for p in ax.patches)
    assert len({p.get_y() for p in ax.patches}) == 10


def test_category_names():
    counts = pd.DataFrame({"Обычные":[10,20],"Подозрительные":[15,20]},
                          index=["Приложения и технологии","Услуги и сервисы"])
    ax = paired_chart(counts, percentages=False).axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == list(counts.index)
    assert ax.get_xlim()[1] == 20
