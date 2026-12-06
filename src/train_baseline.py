"""Select baseline hyperparameters on validation; never read the test file."""
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn

from src.baseline_model import build_baseline
from src.config import BASELINE_MODEL_PATH, REPORTS_DIR, FIGURES_DIR, RANDOM_SEED
from src.labels import LABEL_NAMES
from src.metrics import calculate_metrics, target_checks, TARGETS
from src.training_data import load_development_data

CANDIDATES = tuple((mode, c) for mode in ('word', 'hybrid') for c in (0.1, 1.0, 10.0))


def select_baseline(train, validation, candidates=CANDIDATES):
    """Fit each candidate on train and keep best validation F1, then accuracy.

    Ties are resolved by candidate order. The selected model is not refitted.
    """
    results = []
    best_model, best_row = None, None
    for mode, c in candidates:
        model = build_baseline(c=c, feature_mode=mode)
        start = time.perf_counter()
        model.fit(train['text'], train['label'])
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        predicted = model.predict(validation['text'])
        predict_seconds = time.perf_counter() - start
        row = {'feature_mode': mode, 'C': c,
               'fit_seconds': fit_seconds, 'predict_seconds': predict_seconds,
               **calculate_metrics(validation['label'], predicted)}
        results.append(row)
        if best_row is None or (row['f1'], row['accuracy']) > (best_row['f1'], best_row['accuracy']):
            best_model, best_row = model, row
    if best_model is None:
        raise ValueError('Список конфигураций пуст')
    return best_model, best_row, results


def save_validation_artifacts(model, best, results, manifest, model_path=BASELINE_MODEL_PATH,
                              reports_dir=REPORTS_DIR, figures_dir=FIGURES_DIR):
    model_path, reports_dir, figures_dir = map(Path, (model_path, reports_dir, figures_dir))
    for directory in (model_path.parent, reports_dir, figures_dir):
        directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path, compress=3)
    summary = {'model': 'TF-IDF + Logistic Regression', 'scope': 'validation',
               'selection': 'max F1, then accuracy, then candidate order', 'seed': RANDOM_SEED,
               'sklearn_version': sklearn.__version__, 'numpy_version': np.__version__,
               'train_sha256': manifest['splits']['train']['sha256'],
               'validation_sha256': manifest['splits']['validation']['sha256'],
               'best': best, 'targets': TARGETS, 'target_checks': target_checks(best)}
    (reports_dir / 'baseline_validation.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    pd.DataFrame([{k: v for k, v in row.items() if k != 'confusion_matrix'} for row in results]).to_csv(
        reports_dir / 'baseline_candidates.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(best['confusion_matrix'], annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=[LABEL_NAMES[0], LABEL_NAMES[1]],
                yticklabels=[LABEL_NAMES[0], LABEL_NAMES[1]], ax=ax)
    ax.set(title='TF-IDF + Logistic Regression — Validation', xlabel='Предсказанный класс', ylabel='Истинный класс')
    fig.tight_layout()
    fig.savefig(figures_dir / 'baseline_validation_confusion.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    names = model.named_steps['features'].get_feature_names_out()
    weights = model.named_steps['classifier'].coef_[0]
    order = np.argsort(weights)
    indices = np.r_[order[:20], order[-20:][::-1]]
    pd.DataFrame({'feature': names[indices], 'coefficient': weights[indices]}).drop_duplicates('feature').to_csv(
        reports_dir / 'baseline_top_features.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    return summary


def main():
    train, validation, manifest = load_development_data()
    model, best, results = select_baseline(train, validation)
    for row in results:
        print(f"{row['feature_mode']:6s} C={row['C']:4g} F1={row['f1']:.4f} Accuracy={row['accuracy']:.4f}")
    summary = save_validation_artifacts(model, best, results, manifest)
    print('Выбранная конфигурация:')
    print(json.dumps(summary['best'], ensure_ascii=False, indent=2))
    print(f'Модель сохранена: {BASELINE_MODEL_PATH}')
    print('Test не использовался для обучения или оценки.')


if __name__ == '__main__':
    main()
