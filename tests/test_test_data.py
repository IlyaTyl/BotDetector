import pytest

from src.generate_dataset import save_dataset
from src.split_dataset import save_splits
from src.test_data import load_test_data, verify_provenance


def test_frozen_split(tmp_path):
    raw=tmp_path/'raw.csv'; save_dataset(raw); save_splits(raw,tmp_path)
    test,manifest=load_test_data(tmp_path)
    assert len(test)==1500
    with (tmp_path/'test.csv').open('ab') as f: f.write(b'\n')
    with pytest.raises(ValueError,match='Контрольная сумма'): load_test_data(tmp_path)


def test_provenance():
    m={'splits':{'train':{'sha256':'a'},'validation':{'sha256':'b'}}}
    b={'scope':'validation','train_sha256':'a','validation_sha256':'b'}
    r={'scope':'validation','metadata':{'split_hashes':{'train':'a','validation':'b'}},'best_epoch':1,'model_hashes':{},'best':{}}
    artifact={'metadata':r['metadata'],'best_epoch':1,'model_hashes':{},'best_validation':{}}
    verify_provenance(m,b,artifact,r)
    b['train_sha256']='other'
    with pytest.raises(ValueError): verify_provenance(m,b,artifact,r)
    b['train_sha256']='a'
    artifact['best_epoch']=2
    with pytest.raises(ValueError): verify_provenance(m,b,artifact,r)
