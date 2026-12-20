"""Парные полосы для метрик и числа публикаций."""
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

METRICS = {"accuracy":"Accuracy", "precision":"Precision", "recall":"Recall",
           "f1":"F1-score", "roc_auc":"ROC-AUC"}


def paired_chart(frame, *, percentages):
    if percentages:
        frame = frame.set_index("model")[list(METRICS)].rename(columns=METRICS).T
    if len(frame.columns) != 2 or frame.empty:
        raise ValueError("Для сравнения нужны два ряда значений")
    fig = Figure(figsize=(10, 3.8), layout="constrained")
    ax = fig.subplots()
    for i, (name, values) in enumerate(frame.items()):
        offset = (i - 0.5) * 0.36
        bars = ax.barh([j + offset for j in range(len(values))], values,
                       height=0.31, color=("#2256AA", "#087866")[i], label=name)
        for bar, value in zip(bars, values):
            label = f"{value:.2%}".replace(".", ",") if percentages else str(int(value))
            inside = value >= 0.18 * (1 if percentages else frame.max().max())
            ax.annotate(label, (value, bar.get_y()+bar.get_height()/2),
                        xytext=(-5 if inside else 5, 0), textcoords="offset points",
                        ha="right" if inside else "left", va="center",
                        fontsize=9, color="white" if inside else "#172033")
    ax.set_yticks(range(len(frame)), labels=frame.index)
    ax.invert_yaxis()
    ax.set_xlim(0, 1 if percentages else max(1, frame.max().max()))
    if percentages:
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E4EAF2")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    return fig
