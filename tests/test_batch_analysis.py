import io
from threading import Lock
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.batch_analysis import MAX_ROWS, analyze_batch, export_csv, read_csv_upload


class Baseline:
    classes_=[0,1]  # noqa: RUF012
    def predict_proba(self,texts):
        assert len(texts)<=4
        return np.array([[.2,.8] if 'лайк' in t else [.8,.2] for t in texts])
    def predict(self,texts):
        return self.predict_proba(texts).argmax(axis=1)


def test_csv_utf8_and_order():
    df=read_csv_upload('text;id\n"Привет; мир";1\nNA;2\n"";3\n'.encode('utf-8-sig'),';')
    assert df.text.tolist()==['Привет; мир','NA','']
    assert df.row.tolist()==[1,2,3]

@pytest.mark.parametrize('content',[b'wrong\nx\n',b'text,text\nx,y\n',b'text\n',b'text\na,b\n',b'text\n"unclosed',b'text\n\xff'])
def test_invalid_csv(content):
    with pytest.raises(ValueError): read_csv_upload(content)


def test_limit():
    with pytest.raises(ValueError): read_csv_upload(('text\n'+'a\n'*(MAX_ROWS+1)).encode())


def test_batch_order_errors_progress():
    texts=['привет','лайк','','x'*10001,'лайк','привет','привет','лайк']
    frame=pd.DataFrame({'row':range(1,len(texts)+1),'text':texts})
    progress=[]
    result=analyze_batch(frame,'baseline',Baseline(),lambda done,total:progress.append((done,total)))
    assert result.row.tolist()==list(range(1,9))
    assert result.loc[result.status=='ok','label'].tolist()==[0,1,1,0,0,1]
    assert result.status.tolist()==['ok','ok','error','error','ok','ok','ok','ok']
    assert progress[-1]==(8,8)


def test_rubert_batch_truncation():
    class Tokenizer:
        def __call__(self,texts,**kw):
            if kw.get('return_tensors')=='pt':
                return {'input_ids':torch.zeros((len(texts),2),dtype=torch.long)}
            return {'input_ids':[[1]*len(t) for t in texts]}
    class Model:
        def __call__(self,**kw):
            assert not torch.is_grad_enabled()
            return SimpleNamespace(logits=torch.tensor([[0.,2.]]*len(kw['input_ids'])))
    runtime=SimpleNamespace(lock=Lock(),tokenizer=Tokenizer(),model=Model(),max_length=4)
    result=analyze_batch(pd.DataFrame({'row':[1,2],'text':['abc','abcdef']}),'rubert',runtime)
    assert result.truncated.tolist()==[False,True]
    assert result.label.tolist()==[1,1]


def test_export_formula_protection():
    df=pd.DataFrame({'text':['=1+1',' нормальный','@abc'],'label':[1,0,1]})
    exported=pd.read_csv(io.BytesIO(export_csv(df)),encoding='utf-8-sig')
    assert exported.text.tolist()==["'=1+1",' нормальный',"'@abc"]
    assert df.text.iloc[0]=='=1+1'
