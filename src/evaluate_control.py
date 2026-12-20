"""Запуск из корня проекта: python -m src.evaluate_control."""
import argparse
import hashlib
import json
import os
import platform
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.batch_analysis import MAX_BATCH_SIZE, analyze_batch
from src.check_control import DIGEST, load_control, main as check
from src.config import BASELINE_MODEL_PATH, RUBERT_MODEL_DIR, REPORTS_DIR, INFERENCE_CPU_THREADS
from src.control_charts import draw
from src.control_metrics import align, summarize, by_category, METRICS
from src.predict import load_baseline
from src.rubert_predict import load_rubert


def evaluate(rows, name, threads):
    data = pd.DataFrame({'row': [r['id'] for r in rows], 'text': [r['text'] for r in rows]})
    if name == 'baseline':
        path = Path(BASELINE_MODEL_PATH)
        resource = load_baseline()
    else:
        path = Path(RUBERT_MODEL_DIR) / 'training_metadata.json'
        resource = load_rubert(threads=threads)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    result = analyze_batch(data, name, resource)
    return align(rows, result, name), {'file': path.name, 'sha256': digest}


def save(frames, metadata, root):
    overall = [summarize(f) for f in frames]
    topics = pd.DataFrame([row for f in frames for row in by_category(f)])
    predictions = pd.concat(frames, ignore_index=True)
    root.mkdir(exist_ok=True, parents=True)
    target = root / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        for file, data in [('summary', pd.DataFrame(overall)), ('topics', topics),
                           ('predictions', predictions),
                           ('errors', predictions[predictions.label != predictions.prediction])]:
            data.to_csv(folder / (file+'.csv'), index=False, encoding='utf-8-sig')
        draw(overall, topics, folder)
        report = dict(metadata, overall=overall, control_sha256=DIGEST, scope='control/v1')
        (folder/'report.json').write_text(json.dumps(report, ensure_ascii=False,
                                                     indent=2, allow_nan=False), encoding='utf-8')
        folder.rename(target)
    return target, overall


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', choices=['baseline', 'rubert', 'all'], default='all')
    parser.add_argument('--threads', type=int, default=INFERENCE_CPU_THREADS)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('Число потоков должно быть положительным')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    check()
    rows = load_control()
    frames, artifacts = [], {}
    names = ['baseline', 'rubert'] if args.only == 'all' else [args.only]
    packages = ['pandas', 'scikit-learn', 'numpy', 'matplotlib']
    if 'rubert' in names:
        packages.extend(['torch', 'transformers'])
    for name in names:
        print('Оценка', name, flush=True)
        predictions, artifacts[name] = evaluate(rows, name, args.threads)
        frames.append(predictions)
    metadata = dict(artifacts=artifacts, python=platform.python_version(),
                    packages={p: version(p) for p in packages}, batch=MAX_BATCH_SIZE,
                    rubert_threads=args.threads if 'rubert' in names else None)
    target, overall = save(frames, metadata, REPORTS_DIR/'control'/'v1')
    print(pd.DataFrame(overall)[['model', 'n', *METRICS, 'fp', 'fn']].round(4).to_string(index=False))
    print('Отчёт:', target)


if __name__ == '__main__':
    main()
