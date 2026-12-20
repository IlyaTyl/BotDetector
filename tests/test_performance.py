import unittest
from pathlib import Path
from unittest.mock import Mock

from src.batch_analysis import analyze_batch, read_csv_upload
from src.benchmark import summary
from src.resource_probe import Probe


class PerformanceTests(unittest.TestCase):
    def test_nearest_rank(self):
        self.assertEqual(summary(list(range(40, 0, -1))), {'median_ms': 20.5, 'p95_ms': 38})

    def test_probe_stops_on_failure(self):
        with self.assertRaises(ValueError):
            with Probe() as probe:
                raise ValueError()
        self.assertFalse(probe.thread.is_alive())
        data = probe.summary()
        self.assertGreaterEqual(data['peak_sampled_mib'], data['start_mib'])
        self.assertGreater(data['total_ram_mib'], 0)

    def test_one_pass_and_tie(self):
        model = Mock(classes_=[0, 1])
        model.predict_proba.return_value = [[.5, .5], [.2, .8], [.9, .1]]
        frame = read_csv_upload(b'text\nhello\nworld\nexample\n')
        out = analyze_batch(frame, 'baseline', model)
        self.assertEqual(out.label.tolist(), [0, 1, 0])
        self.assertEqual(out.suspicious_probability.tolist(), [.5, .8, .1])
        model.predict.assert_not_called()
        model.predict_proba.assert_called_once()

    def test_example_with_invalid_row(self):
        path = Path(__file__).resolve().parents[1] / 'examples' / 'system_check.csv'
        model = Mock(classes_=[0, 1])
        model.predict_proba.side_effect = lambda texts: [[.7, .3]] * len(texts)
        out = analyze_batch(read_csv_upload(path.read_bytes()), 'baseline', model)
        self.assertEqual(out.row.tolist(), [1, 2, 3, 4, 5, 6])
        self.assertEqual(out.status.tolist(), ['ok', 'ok', 'error', 'ok', 'ok', 'ok'])
        self.assertEqual(model.predict_proba.call_count, 2)
