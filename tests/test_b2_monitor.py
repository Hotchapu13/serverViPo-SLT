import unittest

import torch

from train_b2 import four_way, review


class B2MonitorTests(unittest.TestCase):
    def test_candidate_groups(self):
        x = torch.eye(8)
        for order in (list(range(8)), [5, 0, 1, 6, 2, 7, 3, 4]):
            self.assertEqual(four_way(x, x, order), {"v2t": 1., "t2v": 1.})
        self.assertEqual(four_way(x, torch.zeros_like(x), list(range(8)))["v2t"], .25)
        with self.assertRaises(FloatingPointError):
            four_way(x, x * float("nan"), list(range(8)))

    def test_warmup_reviews(self):
        def check(history):
            return review(history, [], 0, -1, {})
        self.assertIsNone(check([.22]*4))
        self.assertTrue(check([.22]*5))
        self.assertIsNone(check([.28]*5))
        self.assertTrue(check([.28]*10))
        self.assertTrue(check([.47]*5+[.31]*5))
        self.assertIsNone(check([.31]*25))

    def test_joint_reviews(self):
        beam = dict(empty=0, unique=18, repeat_rate=.33)
        self.assertIsNone(review([], [0, .02, 0], 3, .6, beam))
        self.assertTrue(review([], [0, 0, 0], 3, .6, beam))
        self.assertTrue(review([], [.1]*3, 3, .4, beam))
        self.assertTrue(review([], [.1]*3, 1, .6, dict(beam, unique=2)))
        self.assertTrue(review([], [0]*3, 1, .6, dict(beam, repeat_rate=.8)))
