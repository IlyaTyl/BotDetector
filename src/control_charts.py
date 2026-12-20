"""Офлайн-графики для отчёта, без запуска Streamlit."""
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


def draw(summary, topics, directory):
    fig = Figure(figsize=(10, 4.4), layout='constrained')
    for ax, row in zip(fig.subplots(1, len(summary), squeeze=False)[0], summary):
        cells = [[row['tn'], row['fp']], [row['fn'], row['tp']]]
        ax.imshow(cells, cmap='Blues', vmin=0, vmax=row['n']//2)
        for i in range(2):
            for j in range(2):
                count = cells[i][j]
                ax.text(j, i, str(count), ha='center', va='center', fontsize=17,
                        color='white' if count > row['n']*.28 else '#142e50')
        for setter in [ax.set_xticks, ax.set_yticks]:
            setter([0, 1], ['Обычная', 'Подозрительная'])
        ax.set(title=row['model'], xlabel='Прогноз', ylabel='Разметка')
    fig.savefig(directory/'confusion.png', dpi=160)

    fig = Figure(figsize=(10, 6), layout='constrained')
    ax = fig.subplots()
    pivot = topics.pivot(index='category', columns='model', values='f1')
    for i, name in enumerate(pivot.columns):
        y = [j + (i-(len(pivot.columns)-1)/2)*.38 for j in range(len(pivot))]
        bars = ax.barh(y, pivot[name], height=.34, label=name,
                       color=['#3459a3', '#197567'][i])
        ax.bar_label(bars, labels=[f'{v:.1%}' for v in pivot[name]], padding=3)
    ax.set_yticks(range(len(pivot)), pivot.index)
    ax.set_xlim(0, 1.14)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title('F1 подозрительного класса по темам • 30 примеров на тему', pad=12)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.08), ncol=2, frameon=False)
    fig.savefig(directory/'f1_topics.png', dpi=160)
