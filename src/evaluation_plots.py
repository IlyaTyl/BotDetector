"""Сформировать итоговые сравнительные показатели на основе сохраненных прогнозов и метрик."""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.labels import LABEL_NAMES


def save_plots(directory, summary):
    directory=Path(directory); figures=directory/'figures'; figures.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout(); fig.savefig(figures/name,dpi=180,bbox_inches='tight'); plt.close(fig)
    models=summary['models']
    names={'baseline':'TF-IDF + LR','rubert':'RuBERT'}
    for name,m in models.items():
        fig,ax=plt.subplots(figsize=(7,5)); sns.heatmap(m['confusion_matrix'],annot=True,fmt='d',cmap='Blues',cbar=False,xticklabels=list(LABEL_NAMES.values()),yticklabels=list(LABEL_NAMES.values()),ax=ax)
        ax.set(title=names[name]+' — Test',xlabel='Предсказанный класс',ylabel='Истинный класс'); save(fig,f'{name}_test_confusion.png')
    fig,ax=plt.subplots(figsize=(8,5)); pd.DataFrame({names[k]:{m:v[m] for m in ['accuracy','precision','recall','f1','roc_auc']} for k,v in models.items()}).plot.bar(ax=ax,rot=0); ax.set_ylim(0,1.08); ax.set_ylabel('Значение метрики'); ax.set_title('Сравнение моделей — Test'); save(fig,'test_metrics.png')
    fig,ax=plt.subplots(figsize=(6,6))
    for name,m in models.items():
        roc=pd.read_csv(directory/f'{name}_roc.csv'); ax.plot(roc.fpr,roc.tpr,label=f'{names[name]} (AUC={m["roc_auc"]:.4f})')
    ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='False Positive Rate',ylabel='True Positive Rate',title='ROC — Test'); ax.legend(); save(fig,'test_roc.png')
    fig,ax=plt.subplots(figsize=(7,4)); ax.bar([names[k] for k in models],[v['texts_per_second'] for v in models.values()]); ax.set(ylabel='Публикаций/с',title='Пакетная классификация на CPU'); save(fig,'test_speed.png')
