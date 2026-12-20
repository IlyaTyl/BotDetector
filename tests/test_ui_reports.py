import json

import pytest

from src.ui_reports import load_comparison


def report():
    return {'scope':'test','models':{n:{'accuracy':1,'precision':1,'recall':1,'f1':1,'roc_auc':1,'confusion_matrix':[[750,0],[0,750]],'inference_seconds':3,'load_seconds':1} for n in ('baseline','rubert')}}


def test_nested_report(tmp_path):
    path=tmp_path/'test_evaluation'/'metrics.json'; path.parent.mkdir()
    path.write_text(json.dumps(report()))
    _data,table,actual=load_comparison(tmp_path)
    assert actual==path and table.ms_per_text.tolist()==[2,2]


def test_legacy_report(tmp_path):
    data=report(); data['metadata']={'load_seconds':{'baseline':1,'rubert':2}}
    for m in data['models'].values():
        m['seconds']=m.pop('inference_seconds'); del m['load_seconds']
    (tmp_path/'metrics.json').write_text(json.dumps(data))
    assert load_comparison(tmp_path)[1].load_seconds.tolist()==[1,2]


def test_reject_validation(tmp_path):
    data=report(); data['scope']='validation'; (tmp_path/'metrics.json').write_text(json.dumps(data))
    with pytest.raises(ValueError): load_comparison(tmp_path)


def test_missing_report(tmp_path):
    with pytest.raises(FileNotFoundError): load_comparison(tmp_path)
