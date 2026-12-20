import unittest
from src.check_control import load_control, validate, compare


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.rows = load_control()

    def test_balance(self):
        self.assertEqual(sum(int(r['label']) for r in self.rows), 150)

    def test_duplicate(self):
        self.rows[0]['text'] = self.rows[1]['text'].upper() + '!!'
        with self.assertRaises(ValueError):
            validate(self.rows)

    def test_empty(self):
        self.rows[1]['text'] = '   '
        with self.assertRaises(ValueError):
            validate(self.rows)

    def test_invalid_label(self):
        self.rows[0]['label'] = '2'
        with self.assertRaises(ValueError):
            validate(self.rows)

    def test_missing_row(self):
        with self.assertRaises(ValueError):
            validate(self.rows[:-1])

    def test_overlap(self):
        with self.assertRaisesRegex(ValueError, 'совпадений'):
            compare(self.rows, [self.rows[1]['text'].lower()])
