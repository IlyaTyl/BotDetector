"""Полная дообучение на CPU; загружены только обучающая и валидационная выборки."""
import argparse
import gc
import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from time import perf_counter

import torch

from src.config import (
    BASE_DIR,
    FIGURES_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    RUBERT_MODEL_DIR,
    RUBERT_MODEL_NAME,
)
from src.rubert_checkpoint import (
    checkpoint_path,
    latest_checkpoint,
    read_checkpoint,
    restore_checkpoint,
    save_checkpoint,
)
from src.rubert_data import RubertDataset, make_loader
from src.rubert_model import (
    configure_cpu,
    load_pretrained_classifier,
    load_tokenizer,
    parameter_counts,
)
from src.rubert_reports import save_reports, select_best, write_json
from src.rubert_schedule import make_scheduler, warmup_steps
from src.rubert_training import evaluate_epoch, make_optimizer, train_epoch
from src.training_data import load_development_data


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run_epochs(model, optimizer, scheduler, train_dataset, val_dataset, tokenizer,
               metadata, directory, history=None, log_every=50):
    history = list(history or [])
    settings = metadata['settings']
    for epoch in range(len(history)+1, settings['epochs']+1):
        # Перемешивание с сохранением посевного материала для каждой эпохи обеспечивает воспроизводимость при перезапуске на границе эпох.
        train_loader = make_loader(train_dataset, tokenizer, settings['batch_size'],
                                   shuffle=True, seed=settings['seed']+epoch-1)
        val_loader = make_loader(val_dataset, tokenizer, settings['batch_size'], shuffle=False,
                                 seed=settings['seed'])
        print(f"\nЭпоха {epoch}/{settings['epochs']} | шагов: {len(train_loader)}", flush=True)
        def progress(step):
            if step['step'] == 1 or step['step'] % log_every == 0 or step['step'] == len(train_loader):
                print(f"Шаг {step['step']}/{len(train_loader)}: loss={step['loss']:.5f}; "
                      f"lr={optimizer.param_groups[0]['lr']:.3g}; {step['seconds']:.2f} с", flush=True)
        started = perf_counter()
        train = train_epoch(model, train_loader, optimizer, on_step=progress, scheduler=scheduler)
        train_seconds = perf_counter()-started
        started = perf_counter()
        val = evaluate_epoch(model, val_loader)
        validation_seconds = perf_counter()-started
        if not math.isfinite(val['loss']):
            raise RuntimeError('Неконечное значение Validation Loss')
        row = {'epoch': epoch, 'train_loss': train['loss'], 'validation': val,
               'train_seconds': train_seconds, 'validation_seconds': validation_seconds,
               'lr_end': float(optimizer.param_groups[0]['lr'])}
        history.append(row)
        print(f"Train Loss={row['train_loss']:.5f}; Validation Loss={val['loss']:.5f}; "
              f"Accuracy={val['accuracy']:.4f}; F1={val['f1']:.4f}", flush=True)
        path = save_checkpoint(directory, epoch, model, optimizer, scheduler, metadata, history)
        print(f'Checkpoint: {path}', flush=True)
    return history


def export_best(model, tokenizer, metadata, history, directory, output):
    """Экспортируем только модель/токенизатор без оптимизатора"""
    output = Path(output)
    best = select_best(history)
    # Разрешить восстановление после публикации модели, если запись в отчет не удалась.
    if output.exists():
        manifest_path = output / 'training_metadata.json'
        if manifest_path.is_file():
            saved = json.loads(manifest_path.read_text(encoding='utf-8'))
            if (saved.get('metadata') == metadata and saved.get('best_epoch') == best['epoch']
                    and saved.get('best_validation') == best['validation']):
                hashes = saved['model_hashes']
                files = {p.name for p in output.iterdir() if p.is_file() and p.name != manifest_path.name}
                if files == set(hashes) and all(sha256_file(output/name) == value for name,value in hashes.items()):
                    return hashes
        raise FileExistsError(f'Каталог {output} уже существует. Сначала перенеси его в резервную копию.')
    state = read_checkpoint(checkpoint_path(directory, best['epoch']), metadata)
    model.load_state_dict(state['model'], strict=True)
    del state
    gc.collect()
    model.eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name+'.tmp')
    if temporary.exists():
        raise FileExistsError(f'Остался временный каталог {temporary}; проверь его и удали перед повтором.')
    temporary.mkdir()
    try:
        model.save_pretrained(temporary)
        tokenizer.save_pretrained(temporary)
        if not (temporary/'config.json').is_file() or not list(temporary.glob('*.safetensors')):
            raise RuntimeError('Ожидались конфигурация и веса safetensors')
        hashes = {p.name: sha256_file(p) for p in sorted(temporary.iterdir()) if p.is_file()}
        write_json(temporary/'training_metadata.json', {'metadata':metadata, 'best_epoch':best['epoch'],
                  'best_validation':best['validation'], 'model_hashes':hashes})
        temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return hashes


def main():
    parser = argparse.ArgumentParser(description='Полное дообучение RuBERT на CPU')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--threads', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-length', type=int, default=64)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--warmup-ratio', type=float, default=0.1)
    parser.add_argument('--run-id', default='rubert_run1')
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--local-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not (1 <= args.epochs <= 100 and args.threads > 0 and args.batch_size > 0
            and 2 <= args.max_length <= 512 and math.isfinite(args.learning_rate) and args.learning_rate > 0
            and 0 <= args.warmup_ratio < 1 and args.log_every > 0
            and re.fullmatch(r'[A-Za-z0-9_-]+', args.run_id)):
        parser.error('Некорректные параметры обучения')
    directory = BASE_DIR / 'checkpoints' / args.run_id
    if args.resume:
        resume_path = latest_checkpoint(directory)
    else:
        if directory.exists():
            parser.error('Run уже существует: используй --resume или новый --run-id')
        if Path(RUBERT_MODEL_DIR).exists():
            parser.error('models/rubert уже существует; перенеси готовую модель в резервную копию')
        resume_path = None
    configure_cpu(args.threads, RANDOM_SEED)
    import transformers
    train, val, manifest = load_development_data()
    tokenizer = load_tokenizer(args.local_only)
    model = load_pretrained_classifier(args.local_only)
    train_dataset = RubertDataset(train, tokenizer, args.max_length)
    val_dataset = RubertDataset(val, tokenizer, args.max_length)
    steps = math.ceil(len(train_dataset)/args.batch_size) * args.epochs
    warmup = warmup_steps(steps, args.warmup_ratio)
    settings = {k:getattr(args,k) for k in ('epochs','threads','batch_size','max_length','learning_rate','warmup_ratio')}
    settings['seed'] = RANDOM_SEED
    metadata = {'run_id':args.run_id, 'model_name':RUBERT_MODEL_NAME,
                'base_revision':getattr(model.config,'_commit_hash',None),
                'settings':settings, 'total_steps':steps,'warmup_steps':warmup,
                'torch_version':str(torch.__version__), 'transformers_version':str(transformers.__version__),
                'parameters':parameter_counts(model),
                'split_hashes':{n:manifest['splits'][n]['sha256'] for n in ('train','validation')}}
    if metadata['parameters']['trainable'] != metadata['parameters']['total']:
        raise RuntimeError('Ожидалось полное дообучение всех параметров')
    optimizer = make_optimizer(model, args.learning_rate)
    scheduler = make_scheduler(optimizer, steps, warmup)
    history = []
    if resume_path:
        epoch, history = restore_checkpoint(resume_path, model, optimizer, scheduler, metadata)
        print(f'Восстановлена завершённая эпоха {epoch}', flush=True)
    print(f'CPU | {metadata["parameters"]} | шагов {steps}, warmup {warmup}', flush=True)
    try:
        history = run_epochs(model, optimizer, scheduler, train_dataset, val_dataset, tokenizer,
                             metadata, directory, history, args.log_every)
    except KeyboardInterrupt:
        print('\nОбучение прервано. Возобновление с последней полностью сохранённой эпохи через --resume.', flush=True)
        raise SystemExit(130)
    del optimizer, scheduler
    gc.collect()
    hashes = export_best(model, tokenizer, metadata, history, directory, RUBERT_MODEL_DIR)
    summary = save_reports(history, metadata, REPORTS_DIR, FIGURES_DIR, hashes)
    print(f"Лучшая эпоха: {summary['best_epoch']}; F1={summary['best']['f1']:.4f}")
    print(f'Модель: {RUBERT_MODEL_DIR}\nTest не использовался.')


if __name__ == '__main__':
    main()
