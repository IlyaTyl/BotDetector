import io
import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.check_control import load_control
from src.control_metrics import align, summarize, by_category
from src.evaluate_control import evaluate, save


class TestControlEvaluation(unittest.TestCase):
    def setUp(self):
        self.rows = load_control()
        self.result = pd.DataFrame(self.rows).rename(columns={'id': 'row'})
        self.result['model'] = 'baseline'
        self.result['status'] = 'ok'
        self.result['truncated'] = None
        self.result['label'] = self.result.label.astype(int)
        self.result['suspicious_probability'] = self.result.label * .8 + .1

    def frame(self):
        return align(self.rows, self.result, 'baseline')

    def test_perfect(self):
        info = summarize(self.frame())
        self.assertEqual((info['tn'], info['fp'], info['fn'], info['tp']), (150, 0, 0, 150))
        self.assertEqual(info['f1'], 1)

    def test_auc_uses_scores(self):
        self.result['label'] = 0
        self.result['suspicious_probability'] *= .4
        info = summarize(self.frame())
        self.assertEqual((info['fn'], info['precision'], info['f1'], info['roc_auc']), (150, 0, 0, 1))

    def test_order(self):
        self.result = self.result.iloc[::-1]
        with self.assertRaises(ValueError):
            self.frame()

    def test_invalid_score(self):
        self.result.loc[0, 'suspicious_probability'] = float('nan')
        with self.assertRaises(ValueError):
            self.frame()

    def test_failed_row(self):
        self.result.loc[17, 'status'] = 'error'
        with self.assertRaises(ValueError):
            self.frame()

    def test_topics(self):
        topics = by_category(self.frame())
        self.assertEqual(len(topics), 10)
        self.assertTrue(all(t['n'] == 30 and t['tp'] == 15 for t in topics))

    def test_rubert_input(self):
        self.result['model'] = 'rubert'
        with patch('src.evaluate_control.load_rubert') as loader, \
                patch('src.evaluate_control.RUBERT_MODEL_DIR', Path('x')), \
                patch('pathlib.Path.open', return_value=io.BytesIO(b'manifest')), \
                patch('src.evaluate_control.analyze_batch', return_value=self.result) as batch:
            evaluate(self.rows, 'rubert', 2)
            loader.assert_called_once_with(threads=2)
            self.assertEqual(list(batch.call_args.args[0]), ['row', 'text'])

    def test_reports(self):
        frame = self.frame()
        other = frame.assign(model='rubert', prediction=1-frame.prediction, score=1-frame.score)
        with TemporaryDirectory() as tmp:
            directory, _ = save([frame, other], {}, Path(tmp))
            self.assertEqual(len(pd.read_csv(directory/'errors.csv')), 300)
            self.assertEqual(len(pd.read_csv(directory/'predictions.csv')), 600)
            self.assertEqual(len(pd.read_csv(directory/'topics.csv')), 20)
            report = json.loads((directory/'report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['overall'][1]['fp'], 150)
            for name in ['confusion.png', 'f1_topics.png']:
                self.assertTrue((directory/name).read_bytes().startswith(b'\x89PNG'))
