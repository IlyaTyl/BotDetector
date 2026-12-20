import pandas as pd

from src.evaluation_metrics import evaluate_predictions
from src.evaluation_plots import save_plots


def test_plots(tmp_path):
    frame=pd.DataFrame({'label':[0,1],'category':['a','a'],'template_id':['T01','T01']})
    m,_,_,_,roc=evaluate_predictions(frame,[0,1],[.1,.9])
    m['texts_per_second']=10
    for name in ('baseline','rubert'): roc.to_csv(tmp_path/f'{name}_roc.csv',index=False)
    save_plots(tmp_path,{'models':{'baseline':m,'rubert':m}})
    assert len(list((tmp_path/'figures').glob('*.png')))==5
