"""Окончательная оценка замороженных артефактов на том же тестовом наборе данных."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

from threadpoolctl import threadpool_limits

from src.config import (
    BASELINE_MODEL_PATH,
    INFERENCE_CPU_THREADS,
    REPORTS_DIR,
    RUBERT_MODEL_DIR,
)
from src.evaluation_inference import baseline_predictions, rubert_predictions
from src.evaluation_metrics import evaluate_predictions
from src.metrics import TARGETS, calculate_metrics
from src.predict import load_baseline
from src.rubert_artifacts import read_manifest
from src.rubert_predict import load_rubert
from src.test_data import load_test_data, verify_provenance
from src.training_data import load_development_data


def verify_baseline(model, validation, report):
    best = report['best']
    names = [name for name, _ in model.named_steps['features'].transformer_list]
    expected = ['word'] if best['feature_mode'] == 'word' else ['word', 'char']
    if names != expected or model.named_steps['classifier'].C != best['C']:
        raise ValueError('Конфигурация baseline не соответствует отчёту')
    replay = calculate_metrics(validation.label, model.predict(validation.text))
    if replay['confusion_matrix'] != best['confusion_matrix']:
        raise ValueError('Baseline: результаты Validation не воспроизводятся')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=INFERENCE_CPU_THREADS)
    parser.add_argument('--batch-size',type=int,default=4)
    args=parser.parse_args()
    if min(args.threads,args.batch_size)<1: parser.error('Параметры должны быть положительными')
    frame, manifest=load_test_data()
    report=Path(REPORTS_DIR)
    b_report=json.loads((report/'baseline_validation.json').read_text(encoding='utf-8'))
    r_report=read_manifest(RUBERT_MODEL_DIR)
    r_validation=json.loads((report/'rubert_validation.json').read_text(encoding='utf-8'))
    verify_provenance(manifest,b_report,r_report,r_validation)
    _, validation, _ = load_development_data()
    texts=frame.text.tolist()
    out=report/'test_evaluation'; out.mkdir(parents=True,exist_ok=True)
    summary={'scope':'test','rows':len(frame),'split_hashes':{k:v['sha256'] for k,v in manifest['splits'].items()},'device':'cpu','platform':platform.platform(),'threads':args.threads,'batch_size':args.batch_size,'baseline_sha256':hashlib.sha256(Path(BASELINE_MODEL_PATH).read_bytes()).hexdigest(),'rubert_model_hashes':r_report['model_hashes'],'rubert_best_epoch':r_report['best_epoch'],'targets':TARGETS,'models':{}}
    with threadpool_limits(limits=args.threads):
        for name in ('baseline','rubert'):
            print('Оценка:',name,flush=True)
            start=time.perf_counter()
            if name=='baseline':
                model=load_baseline(); load_seconds=time.perf_counter()-start
                verify_baseline(model,validation,b_report)
                labels,scores,seconds,truncated=baseline_predictions(model,texts,args.batch_size)
                del model
            else:
                runtime=load_rubert(RUBERT_MODEL_DIR,args.threads); load_seconds=time.perf_counter()-start
                labels,scores,seconds,truncated=rubert_predictions(runtime,texts,args.batch_size)
                del runtime
            metrics,checks,rows,groups,roc=evaluate_predictions(frame,labels,scores)
            for suffix,data in [('predictions',rows),('errors',rows[rows.error_type!='correct']),('groups',groups),('roc',roc)]:
                data.to_csv(out/f'{name}_{suffix}.csv',index=False,encoding='utf-8-sig')
            summary['models'][name]={**metrics,'target_checks':checks,'load_seconds':load_seconds,'inference_seconds':seconds,'texts_per_second':len(frame)/seconds,'truncated':truncated}
            print(json.dumps(summary['models'][name],ensure_ascii=False,indent=2))
    (out/'metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    from src.evaluation_plots import save_plots
    save_plots(out,summary)

if __name__=='__main__': main()
