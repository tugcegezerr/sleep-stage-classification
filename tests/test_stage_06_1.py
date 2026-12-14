from pathlib import Path
import sys
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/training"))
from cnn_lstm import SleepCNNLSTM
from pilot_cnn import PilotCNN


class EncoderAdaptationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_partial_updates_last_convolution_and_keeps_bn_frozen(self):
        model = SleepCNNLSTM(PilotCNN()).configure_encoder("partial").train()
        convs = [layer for layer in model.encoder if isinstance(layer, nn.Conv1d)]
        bn = [layer for layer in model.encoder if isinstance(layer, nn.BatchNorm1d)]
        before = [layer.running_mean.clone() for layer in bn]
        original = convs[-1].weight.detach().clone()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0001)
        loss = nn.functional.cross_entropy(model(torch.randn(2, 5, 1, 3000),
                                                  torch.ones(2, 5, dtype=torch.bool)), torch.tensor([0, 1]))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        self.assertTrue(all(layer.weight.grad is None for layer in convs[:-1]))
        self.assertFalse(torch.equal(original, convs[-1].weight))
        self.assertTrue(all(not layer.training and layer.weight.grad is None for layer in bn))
        for layer, expected in zip(bn, before):
            torch.testing.assert_close(layer.running_mean, expected)

    def test_full_updates_encoder_and_padding_does_not_enter_bn(self):
        torch.manual_seed(123)
        first = SleepCNNLSTM(PilotCNN(), dropout=0).configure_encoder("full").train()
        second = SleepCNNLSTM(PilotCNN(), dropout=0).configure_encoder("full").train()
        second.load_state_dict(first.state_dict())
        x = torch.randn(2, 5, 1, 3000)
        mask = torch.tensor([[False, False, True, True, True], [True] * 5])
        changed = x.clone()
        changed[~mask] = 10_000
        logits = first(x, mask)
        torch.testing.assert_close(logits, second(changed, mask))
        torch.testing.assert_close(first.encoder[1].running_mean, second.encoder[1].running_mean)
        self.assertEqual(int(first.encoder[1].num_batches_tracked), 1)
        logits.sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in first.encoder.parameters()))
