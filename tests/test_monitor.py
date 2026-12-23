import unittest
from unittest.mock import patch

from train_how2sign import data_batches, repetitive, review_reason, select_probe, step, torch


class MonitorTest(unittest.TestCase):
    def test_persistent_signals(self):
        bad = dict(gain=-.01, unique=15, empty=0, repeat_rate=.9)
        self.assertIsNone(review_reason([bad]*2, 1, .1, 0))
        self.assertIsNotNone(review_reason([bad]*3, 1, .1, 0))
        good = dict(bad, gain=.06, repeat_rate=.2)
        self.assertIsNone(review_reason([good]*3, 3, .6, .4986))
        self.assertIsNotNone(review_reason([good]*3, 3, .45, .4986))
        self.assertTrue(repetitive("one two three four " * 3))
        self.assertFalse(repetitive("one two three four " * 2))

    def test_deterministic_ids(self):
        rows = [{"combined": 1100-i} for i in range(1000)]
        ids = select_probe(rows)
        self.assertEqual(ids, select_probe(rows))
        self.assertEqual(len(set(ids)), 96)
        self.assertEqual(ids, sorted(ids, reverse=True))

    def test_resume_order(self):
        class Dataset(list):
            @staticmethod
            def collate_fn(samples):
                return samples
        ds = Dataset(range(48))
        order = list(reversed(ds))
        cfg = dict(workers=0, seed=42, batch_size=4)
        full = list(data_batches(ds, order, cfg, 0, 2))
        self.assertEqual(full[4:], list(data_batches(ds, order, cfg, 16, 2)))
        self.assertEqual([], list(data_batches(ds, order, cfg, 48, 2)))

    def test_bad_gradient_never_steps(self):
        m = torch.nn.Linear(1, 1)
        opt = torch.optim.AdamW(m.parameters())
        m.weight.grad = torch.full_like(m.weight, float("nan"))
        with patch.object(opt, "step") as update:
            with self.assertRaises(RuntimeError):
                step(m, opt)
            update.assert_not_called()
