import pandas as pd
import pytest

from src.evaluation_metrics import evaluate_predictions


def frame():
    return pd.DataFrame({'label':[0,0,1,1],'category':['a']*4,'template_id':['T01']*4})


def test_metrics_and_groups():
    m,checks,rows,groups,roc=evaluate_predictions(frame(),[0,1,0,1],[.1,.7,.4,.9])
    assert m['confusion_matrix']==[[1,1],[1,1]]
    assert m['roc_auc']==.75
    assert rows.error_type.tolist()==['correct','FP','FN','correct']
    assert groups.fn.tolist()==[1,1]
    assert not checks['accuracy']


def test_invalid_scores():
    with pytest.raises(ValueError): evaluate_predictions(frame(),[0,1,0,1],[.1,.7,float('nan'),.9])
