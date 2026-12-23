import unittest

import torch
from torch.nn.utils.rnn import pad_sequence

from modules.ff import IMTM_CMTM, pad_visual_parts


class TemporalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = IMTM_CMTM(8, 8, num_heads=2, num_layers=1)

    def test_integer_lengths(self):
        conv = self.model.temporal_conv
        self.assertEqual(conv.minimum, 16)
        lengths = torch.arange(14, 83)
        actual = conv.update_lgt(lengths)
        self.assertEqual(actual.dtype, torch.long)
        self.assertTrue(torch.equal(actual, (lengths - 12) // 4))

    def test_edges_forward_backward(self):
        for n in range(1, 21):
            for sizes in ([n], [n, 43]):
                with self.subTest(sizes=sizes):
                    self.model.zero_grad(set_to_none=True)
                    raw = [torch.randn(i, 8, requires_grad=True) for i in sizes]
                    rows = [pad_visual_parts([x], 16) for x in raw]
                    batch = pad_sequence(rows, batch_first=True)
                    lengths = torch.tensor(list(map(len, rows)))
                    out = self.model(batch.transpose(1, 2), lengths)
                    self.assertEqual(out["feat_len"].tolist(), [max(1, (i-12)//4) for i in sizes])
                    y = out["visual_feat"]
                    self.assertTrue(torch.isfinite(y).all())
                    y.square().mean().backward()
                    for t in [*raw, *self.model.parameters()]:
                        self.assertIsNotNone(t.grad)
                        self.assertTrue(torch.isfinite(t.grad).all())

    def test_repeat_stays_in_first_modality(self):
        for n in (14, 15, 16, 21):
            x = torch.arange(n).view(n, 1)
            y = pad_visual_parts([x[:-1], x[-1:]], 16)
            self.assertTrue(torch.equal(y[:n-1], x[:-1]))
            self.assertTrue((y[n-1:-1] == n-2).all())
            self.assertEqual(y[-1].item(), n-1)
            self.assertEqual(len(y), max(16, n))

    def test_invalid_length_fails_before_attention(self):
        for n in [0, 14, 15, 45]:
            with self.assertRaises(ValueError):
                self.model(torch.randn(2, 8, 40), torch.tensor([n, 40]))
        with self.assertRaises(ValueError):
            pad_visual_parts([torch.empty(0, 8)], 16)
