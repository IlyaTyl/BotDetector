"""Проверка двух локальных моделей в независимых процессах."""
import argparse
import io
import json
import math
import os
import platform
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter
from src.config import REPORTS_DIR, INFERENCE_CPU_THREADS
from src.resource_probe import Probe
BASE_DIR = Path(__file__).resolve().parents[1]

TEXTS = ['После работы зашёл за книгой, но магазин уже закрылся.',
         'Давайте обменяемся лайками! Отвечу каждому!',
         'Не оставляйте одинаковых комментариев под новостью.',
         'Спасибо за обзор! Чем вы снимали вечером?']


def summary(values):
    return {'median_ms': statistics.median(values),
            'p95_ms': sorted(values)[math.ceil(len(values)*.95)-1]}


def measure(name, threads):
    from src.predict import load_baseline, predict_text
    from src.rubert_predict import load_rubert, predict_rubert
    from src.batch_analysis import analyze_batch, export_csv, MAX_BATCH_SIZE
    from threadpoolctl import threadpool_limits
    import pandas as pd

    call = predict_text if name == 'baseline' else predict_rubert
    with threadpool_limits(limits=threads):
        start = perf_counter()
        resource = load_baseline() if name == 'baseline' else load_rubert(threads=threads)
        load = perf_counter()-start
        loaded = Probe().rss()
        start = perf_counter()
        first = call(TEXTS[0], resource)
        first_ms = (perf_counter()-start)*1000
        expected, times = [], []
        for i in range(40):
            start = perf_counter()
            result = call(TEXTS[i % len(TEXTS)], resource)
            times.append((perf_counter()-start)*1000)
            if result['label'] not in (0,1) or not 0 <= result['suspicious_probability'] <= 1:
                raise ValueError('Некорректный результат')
            if i < len(TEXTS):
                expected.append(result['label'])
        texts = TEXTS*25
        frame = pd.DataFrame({'row':range(1,101), 'text':texts})
        runs = []
        for _ in range(3):
            start = perf_counter()
            out = analyze_batch(frame, name, resource)
            runs.append(perf_counter()-start)
            if out.label.tolist() != expected*25 or out.row.tolist() != frame.row.tolist():
                raise ValueError('Расхождение меток или порядка записей в пакете')
        restored = pd.read_csv(io.BytesIO(export_csv(out)))
        if restored.text.tolist() != texts or restored.label.tolist() != expected*25:
            raise ValueError('Ошибка экспорта CSV')
        if first['label'] != expected[0]:
            raise ValueError('Нестабильная метка первого запроса')
    return dict(load_s=load, loaded_rss_mib=loaded, first_ms=first_ms,
                single_40=summary(times), batch_size=MAX_BATCH_SIZE,
                batch_100_seconds=runs, texts_per_second=100/statistics.median(runs))


def interface():
    start = perf_counter()
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(BASE_DIR/'app.py'), default_timeout=60).run()
    elapsed = perf_counter()-start
    if app.exception or not app.text_area or not any(t.value == 'Анализ текста' for t in app.title):
        raise RuntimeError(f'Проверьте главную страницу: {app.exception}')
    app.text_area[0].set_value('  ')
    next(b for b in app.button if b.label == 'Анализировать').click().run()
    if app.exception or not any('непустой' in e.value for e in app.error):
        raise RuntimeError('Проверка пустого ввода не пройдена')
    return {'app_test_first_render_s':elapsed, 'empty_input_handled':True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', choices=['desktop','laptop'], default='desktop')
    parser.add_argument('--threads', type=int, default=INFERENCE_CPU_THREADS)
    parser.add_argument('--only', choices=['baseline','rubert','ui','all'], default='all')
    parser.add_argument('--worker', choices=['baseline','rubert','ui'], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('Нужно хотя бы 1 поток')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS=str(args.threads),
                      MKL_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads))
    if args.worker:
        with Probe() as probe:
            info = interface() if args.worker=='ui' else measure(args.worker,args.threads)
        print(json.dumps({**info,'memory':probe.summary()},allow_nan=False))
        return
    directory = REPORTS_DIR/'performance'
    directory.mkdir(parents=True,exist_ok=True)
    file = directory / (args.profile + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.json')
    result = {'profile':args.profile,'threads':args.threads,'python':platform.python_version(),
              'platform':platform.platform(),'cpu':platform.processor(),'checks':{}}
    failed = []
    for name in (['baseline','rubert','ui'] if args.only=='all' else [args.only]):
        print('Проверка',name,flush=True)
        run = subprocess.run([sys.executable,'-m','src.benchmark','--worker',name,
                              '--threads',str(args.threads)],cwd=BASE_DIR,stdout=subprocess.PIPE)
        try:
            if run.returncode:
                raise RuntimeError(f'Код завершения {run.returncode}')
            info = json.loads(run.stdout.splitlines()[-1])
            result['checks'][name] = info
            print(json.dumps(info,indent=2))
        except (IndexError, ValueError, RuntimeError) as error:
            failed.append(name)
            result['checks'][name] = {'error':str(error)}
        file.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(file)
    if failed:
        raise SystemExit('Не пройдены проверки: '+', '.join(failed))


if __name__ == '__main__':
    main()
