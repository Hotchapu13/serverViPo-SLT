from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch

from b2_compare import check_rows, decode
from continue_b2 import milestone_reason, require_parent, one_update


class Dev:
    files = ["a", "b", "c"]
    text = {k: "one two three four" for k in files}

    def __getitem__(self, index):
        return self.text[self.files[index]]

    def __len__(self):
        return len(self.files)

    def collate_fn(self, examples):
        return (None, None, None, None, examples)


class FakeModel:
    def __init__(self, out):
        self.llm = SimpleNamespace(generate=self.generate)
        self.tokenizer = SimpleNamespace(eos_token_id=1)
        self.calls = []
        self.out = out

    def eval(self):
        return self

    def generate(self, n, **kwargs):
        self.calls.append((n, kwargs))
        if len(self.calls) == 1:
            (self.out/"PAUSE").touch()
        return torch.ones((n, 2), dtype=torch.long)

    def __call__(self, batch):
        self.llm.generate(n=len(batch))
        return batch, batch


class ContinuationTests(unittest.TestCase):
    def test_parent_and_review(self):
        state = dict(epoch=55, updates=98890, offset=0, samples=0)
        require_parent(state)
        for field in state:
            with self.assertRaises(ValueError):
                require_parent(dict(state, **{field: 1}))
        scores = dict(original={"BLEU-4": 1.5}, block4={"BLEU-4": 3.})
        self.assertTrue(milestone_reason(scores, scores, 2.7, 2.8))
        self.assertIsNone(milestone_reason(scores, scores, 2.7, 2.6))
        self.assertIsNone(milestone_reason(scores, dict(scores, original={"BLEU-4": 1.6}), 2.7, 2.8))

    def test_pause_resume_including_final_singleton(self):
        with tempfile.TemporaryDirectory() as tmp, patch("b2_compare.inputs", side_effect=lambda x: (x[4],)), \
             patch("b2_compare.shutil.disk_usage", return_value=SimpleNamespace(free=100*1024**3)):
            out = Path(tmp)
            model = FakeModel(out)
            with self.assertRaises(InterruptedError):
                decode(model, Dev(), out, 5, "block4", "abc")
            self.assertEqual(model.llm.generate, model.generate)
            (out/"PAUSE").unlink()
            with self.assertRaises(ValueError):
                decode(model, Dev(), out, 5, "block4", "changed")
            rows, metrics = decode(model, Dev(), out, 5, "block4", "abc")
            self.assertEqual(len(rows), 3)
            self.assertEqual(metrics["missing_eos"], 0)
            self.assertEqual(model.calls, [(2, {"no_repeat_ngram_size": 4}), (1, {"no_repeat_ngram_size": 4})])
            decode(model, Dev(), out, 5, "original", "abc")
            self.assertEqual(model.calls[-1], (1, {}))
            with self.assertRaises(ValueError):
                check_rows(rows[::-1], Dev(), True)

    def test_weight_microbatches_and_never_warm_up(self):
        with patch("continue_b2.microbatch", side_effect=[{"loss": 1.}, {"loss": 3.}]) as micro, \
             patch("continue_b2.step", return_value=4.) as step:
            totals, n, norm = one_update(None, None, iter(["a", "b"]), [[1, 2], [3, 4, 5, 6]])
            self.assertEqual((totals["loss"], n, norm), (14., 6, 4.))
            self.assertEqual([c.args[2:] for c in micro.call_args_list], [(3., False), (1.5, False)])
            step.assert_called_once()

    def test_ongoing_reviews(self):
        from continue_b2 import full_validation
        self.assertEqual([i for i in range(6, 11) if full_validation(i, False)], [7, 10])
        self.assertEqual([i for i in range(11, 23) if full_validation(i, True)], [12, 15, 18, 21])

    def test_first_actual_decay_after_resume(self):
        from continue_b2 import step_scheduler

        def scheduler():
            opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=.0002)
            return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=5, factor=.2)

        s = scheduler()
        self.assertIsNone(step_scheduler(s, 2.8775))
        for _ in range(3):
            self.assertIsNone(step_scheduler(s, 2.8))
        self.assertIsNone(step_scheduler(s, 3.1))
        self.assertEqual(s.num_bad_epochs, 0)
        for _ in range(5):
            self.assertIsNone(step_scheduler(s, 3.0))
        resumed = scheduler()
        resumed.load_state_dict(s.state_dict())
        self.assertAlmostEqual(resumed.optimizer.param_groups[0]["lr"], .0002)
        self.assertIn("decayed", step_scheduler(resumed, 3.0))
        self.assertAlmostEqual(resumed.optimizer.param_groups[0]["lr"], .00004)
        self.assertEqual(resumed.num_bad_epochs, 0)
        self.assertIsNone(step_scheduler(resumed, 3.2))
