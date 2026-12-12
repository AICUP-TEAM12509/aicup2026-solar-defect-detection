from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from aicup_solar.sparse_loss import labeled_causal_loss
from aicup_solar.synthetic import generate_samples
from aicup_solar.text_pipeline import (configured_scorer, fit_representatives,
                                      baseline_describe, paired_crops)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sparse_causal_loss_matches_full_loss_and_gradients(dtype):
    torch.manual_seed(3)
    hidden = torch.randn(3, 9, 7, dtype=dtype, requires_grad=True)
    head = torch.nn.Linear(7, 31, dtype=dtype)
    labels = torch.randint(0, 31, (3, 9))
    labels[0, :6] = -100
    labels[1, [0, 3, 6, 8]] = -100
    labels[2, :] = -100  # padded/ignored row
    full = F.cross_entropy(head(hidden[:, :-1]).float().reshape(-1, 31), labels[:, 1:].reshape(-1))
    full_grad = torch.autograd.grad(full, (hidden, head.weight, head.bias))
    sparse = labeled_causal_loss(hidden, head, labels)
    sparse_grad = torch.autograd.grad(sparse, (hidden, head.weight, head.bias))
    torch.testing.assert_close(sparse, full, rtol=1e-6, atol=1e-6)
    for actual, expected in zip(sparse_grad, full_grad):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
    with pytest.raises(ValueError, match="No labeled"):
        labeled_causal_loss(hidden, head, torch.full_like(labels, -100))


def test_baseline_groups_and_aligned_explicit_scaled_crops():
    samples = generate_samples(12, seed=7)
    scorer = configured_scorer({"kind": "placeholder_exact"})
    representatives = fit_representatives(samples[:8], scorer)
    predictions = baseline_describe(samples[8:], representatives)
    assert all(i.text == representatives[i.label] for s in predictions for i in s.instances)
    with pytest.raises(ValueError, match="no training description"):
        baseline_describe(samples, {})
    inputs = [dict(name="rgb", channels=[0, 1, 2], scaling=dict(method="identity_uint8")),
              dict(name="ir", channels=[0], scaling=dict(method="fixed_range", range=[0, 65535]))]
    images, bounds = paired_crops(samples[0], samples[0].instances[0], inputs, expansion=.2)
    assert len(images) == 2 and images[0].size == images[1].size
    x0, y0, x1, y1 = bounds
    np.testing.assert_array_equal(np.array(images[0]), samples[0].images["rgb"][y0:y1, x0:x1])
    assert np.array(images[1]).dtype == np.uint8
    assert samples[0].instances[0].text is not None
