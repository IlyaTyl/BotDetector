import json
from src.generate_dataset import build_dataset
from src.split_dataset import split_dataset
from src.eda import summarize, generate_report


def test_summary():
    train = split_dataset(build_dataset())['train']
    summary = summarize(train)
    assert summary['scope'] == 'train'
    assert summary['rows'] == 7000
    assert summary['classes'] == {'0': 3500, '1': 3500}
    assert summary['statistics_by_label']['0']['char_count']['mean'] > 0


def test_report_files(tmp_path):
    train = split_dataset(build_dataset())['train']
    figures = tmp_path / 'figures'
    generate_report(train, tmp_path, figures)
    assert len(list(figures.glob('*.png'))) == 8
    assert all(p.stat().st_size > 0 for p in figures.glob('*.png'))
    assert json.loads((tmp_path / 'eda.json').read_text(encoding='utf-8'))['rows'] == 7000
    assert (tmp_path / 'train_text_features.csv').exists()
