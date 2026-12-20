import pandas as pd
import pytest

from src.baseline_model import build_baseline
from src.evaluate import verify_baseline
from src.metrics import calculate_metrics


def test_baseline_replay():
    df=pd.DataFrame({'text':['обычный текст','обычный пост','взаимный лайк','взаимный актив'],'label':[0,0,1,1]})
    model=build_baseline(1.,'word').fit(df.text,df.label)
    best={'C':1.,'feature_mode':'word',**calculate_metrics(df.label,model.predict(df.text))}
    verify_baseline(model,df,{'best':best})
    best['C']=2.
    with pytest.raises(ValueError): verify_baseline(model,df,{'best':best})
