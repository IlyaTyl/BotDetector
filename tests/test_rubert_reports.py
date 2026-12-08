from src.rubert_reports import select_best, save_reports


def row(epoch, f1, accuracy):
    return {'epoch':epoch,'train_loss':.5,'validation':{'loss':.4,'f1':f1,'accuracy':accuracy,
            'precision':.8,'recall':.8,'confusion_matrix':[[8,2],[2,8]],'rows':20},
            'train_seconds':1.,'validation_seconds':.1,'lr_end':.00001}


def test_selection_uses_validation_only():
    assert select_best([row(1,.8,.9),row(2,.9,.9),row(3,.9,.9)])['epoch'] == 2
    assert select_best([row(1,.9,.8),row(2,.9,.9)])['epoch'] == 2


def test_report_artifacts(tmp_path):
    result=save_reports([row(1,.8,.8),row(2,.9,.9)],{'model_name':'test'},tmp_path,tmp_path/'figures',{})
    assert result['best_epoch']==2 and result['scope']=='validation'
    assert len(list(tmp_path.glob('*.json')))==2
    assert (tmp_path/'rubert_history.csv').is_file()
    assert len(list((tmp_path/'figures').glob('*.png')))==3
