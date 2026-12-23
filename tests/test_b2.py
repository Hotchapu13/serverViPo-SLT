import json
import unittest
from pathlib import Path

import torch

from b2_model import masked_pool, plan


class B2Tests(unittest.TestCase):
    def test_masked_mean_and_gradients(self):
        x = torch.tensor([[[1., 0.], [0., 1.], [100., -300.]]], requires_grad=True)
        actual = masked_pool(x, torch.tensor([[1, 1, 0]]))
        expected = masked_pool(x[:, :2], torch.ones(1, 2))
        torch.testing.assert_close(actual, expected)
        actual[0, 0].backward()
        self.assertEqual(x.grad[0, 2].abs().sum().item(), 0)
        self.assertGreater(x.grad[0, 0].abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            masked_pool(x, torch.zeros(1, 3))

    def test_epoch_plan_and_resume_boundary(self):
        cfg = json.loads(Path("configs/h2s_b2.json").read_text())
        rows = [{"combined": i % 1200} for i in range(28769)]
        updates = plan(rows, cfg, 4)
        self.assertEqual(len(updates), 1798)
        self.assertEqual(updates[320:], plan(rows, cfg, 4)[320:])
        self.assertNotEqual(updates, plan(rows, cfg, 5))
        seen = []
        for update in updates:
            self.assertIn(sum(map(len, update)), (16, 17))
            for ids in update:
                maximum = max(rows[i]["combined"] for i in ids)
                limit = 2 if maximum >= 1024 else 4 if maximum >= 512 else 8
                self.assertTrue(2 <= len(ids) <= limit)
                seen.extend(ids)
        self.assertEqual(sorted(seen), list(range(len(rows))))
