import json

import joblib
import pandas as pd

from src.train_baseline import save_validation_artifacts, select_baseline


def test_selection_and_artifacts(tmp_path):
    train = pd.DataFrame({'text': ['обычный спокойный отзыв', 'обычный спокойный текст',
                                  'поддержка лайк лайк', 'поддержка лайк актив'], 'label': [0, 0, 1, 1]})
    validation = pd.DataFrame({'text': ['обычный спокойный пост', 'поддержка лайк пост'], 'label': [0, 1]})
    candidates = [('word', 1.0), ('hybrid', 1.0)]
    model, best, rows = select_baseline(train, validation, candidates)
    assert len(rows) == 2
    assert best['f1'] == max(r['f1'] for r in rows)
    manifest = {'splits': {'train': {'sha256': 'train'}, 'validation': {'sha256': 'validation'}}}
    path = tmp_path / 'model.joblib'
    report = save_validation_artifacts(model, best, rows, manifest, path, tmp_path, tmp_path)
    assert report['scope'] == 'validation'
    assert json.loads((tmp_path / 'baseline_validation.json').read_text(encoding='utf-8')) == report
    assert (tmp_path / 'baseline_validation_confusion.png').is_file()
    assert (tmp_path / 'baseline_candidates.csv').is_file()
    assert (tmp_path / 'baseline_top_features.csv').is_file()
    assert joblib.load(path).predict(validation['text']).tolist() == model.predict(validation['text']).tolist()
