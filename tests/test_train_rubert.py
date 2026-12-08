from types import SimpleNamespace
import random
import torch
import pandas as pd
from src.rubert_data import RubertDataset
from src.rubert_training import make_optimizer
from src.rubert_schedule import make_scheduler
from src.rubert_checkpoint import restore_checkpoint, checkpoint_path
from src.train_rubert import run_epochs, export_best
from test_rubert_data import FakeTokenizer


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.emb=torch.nn.Embedding(4,4); self.dropout=torch.nn.Dropout(.2); self.head=torch.nn.Linear(4,2)
    def forward(self,input_ids,attention_mask,labels):
        hidden=self.emb(input_ids)*attention_mask.unsqueeze(-1)
        logits=self.head(self.dropout(hidden.sum(1)))
        return SimpleNamespace(loss=torch.nn.functional.cross_entropy(logits,labels),logits=logits)
    def save_pretrained(self,path):
        from safetensors.torch import save_file
        save_file(self.state_dict(),str(path/'model.safetensors'))
        (path/'config.json').write_text('{}')


class Tokenizer(FakeTokenizer):
    def save_pretrained(self,path):
        (path/'tokenizer_config.json').write_text('{}')


def test_resume_and_export(tmp_path):
    torch.set_num_threads(1); torch.manual_seed(42); random.seed(42)
    tok=Tokenizer(); data=RubertDataset(pd.DataFrame({'text':['а','б в','в г д','е'],'label':[0,1,1,0]}),tok)
    metadata={'run_id':'test','settings':{'epochs':2,'batch_size':2,'seed':42}}
    m=Toy(); o=make_optimizer(m,.01); s=make_scheduler(o,4,1)
    history=run_epochs(m,o,s,data,data,tok,metadata,tmp_path/'original')
    expected={k:v.clone() for k,v in m.state_dict().items()}
    # Copy only epoch 1 into another run directory and resume epoch 2.
    import shutil
    resume=tmp_path/'resume'; resume.mkdir()
    path=resume/'epoch_001.pt'; shutil.copy(checkpoint_path(tmp_path/'original',1),path)
    m2=Toy(); o2=make_optimizer(m2,.01); s2=make_scheduler(o2,4,1)
    epoch,previous=restore_checkpoint(path,m2,o2,s2,metadata)
    assert epoch==1
    history2=run_epochs(m2,o2,s2,data,data,tok,metadata,resume,previous)
    assert all(torch.equal(expected[k],v) for k,v in m2.state_dict().items())
    assert history[1]['validation']==history2[1]['validation']
    hashes=export_best(m2,tok,metadata,history2,resume,tmp_path/'model')
    assert 'model.safetensors' in hashes
    assert hashes==export_best(m2,tok,metadata,history2,resume,tmp_path/'model')
