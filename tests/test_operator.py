import argparse
import os

import pytest
import torch

from thesis_gs.deform import DeformGRU, time_freqs
from thesis_gs.gaussians import GaussianField
from thesis_gs.ns_operator import frame_split, predict, refine_gauss, train_operator, training_batch
from thesis_gs.operators import OUTPUT, SPATIAL, TEMPORAL, OpNet


def test_render_many_equals_render():
    f = GaussianField(2, (128, 128), h=10, nonneg=False, wrap=True)
    p = torch.stack([f.make(torch.rand(20, 2) * 128, 2.0, torch.randn(20)) for _ in range(3)])
    a = f.render_many(p)
    assert all(torch.allclose(a[i], f.render(p[i]), atol=1e-5) for i in range(3))


@pytest.mark.parametrize("spatial", SPATIAL)
@pytest.mark.parametrize("temporal", TEMPORAL)
@pytest.mark.parametrize("output", OUTPUT)
def test_operator_shapes_any_length(spatial, temporal, output):
    net = OpNet(spatial, temporal, output, d=16, layers=1)
    for T in (5, 9):
        y = net(torch.randn(2, T, 128, 128), (torch.rand(2, T, 128, 128) < 0.1).float(), torch.tensor([0, 3]))
        assert y.shape == ((2, 2, 128, 128) if output == "grid" else (2, 2, 2048, 6))
    y.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_operator_never_sees_hidden_pixels():
    """Changing the field outside the observed pixels (and in hidden frames) must not change the output."""
    net, f = OpNet("fourier", "frac", "grid", d=16, layers=1).eval(), GaussianField(2, (128, 128), 10, False, True)
    obs, mask = torch.randn(9, 128, 128), (torch.rand(9, 128, 128) < 0.1).float()
    train, _, test, _ = frame_split(9, [])
    keep = torch.zeros(9, 1, 1)
    keep[train] = 1
    other = torch.where(mask * keep > 0, obs, torch.randn_like(obs))
    assert torch.equal(predict(net, f, obs, mask, train)[0], predict(net, f, other, mask, train)[0])
    assert not torch.allclose(predict(net, f, obs, mask, train)[0], predict(net, f, obs, mask, train + test)[0])


def _args(**k):
    d = dict(op_spatial="fourier", op_temporal="conv", op_output="grid", op_width=16, op_layers=1, op_flows=2,
             op_steps=6, op_batch=1, op_decode=2, op_lr=1e-3, op_ratio=0.1, frames=6, frame_dt=0.05, seeds=[0],
             op_max_hours=None, window=10, op_refine_iters=60, transport_pairs=2)
    return argparse.Namespace(**{**d, **k})


def test_training_continues_from_checkpoint(tmp_path):
    flows = torch.randn(2, 6, 128, 128).half()
    with pytest.raises(SystemExit) as e:
        train_operator(_args(op_max_hours=1e-9), flows, str(tmp_path), 0, "cpu")
    assert e.value.code == 3 and torch.load(tmp_path / "ckpt.pt", weights_only=False)["step"] == 1
    _, hist, _ = train_operator(_args(), flows, str(tmp_path), 0, "cpu")
    assert [h["step"] for h in hist] == [1, 2, 3, 4, 5, 6]
    _, hist, _ = train_operator(_args(op_lr=2e-3), flows, str(tmp_path), 0, "cpu")
    assert hist[0]["step"] == 1                              # other settings: not continued


def test_training_batch_hides_frames_and_keeps_the_forcing_phase():
    yy = torch.arange(128).float()
    flows = torch.cos(4 * 2 * torch.pi * yy / 128).expand(1, 21, 128, 128).half()
    w, m = training_batch(flows, _args(op_batch=8), torch.Generator().manual_seed(0), "cpu")
    assert torch.allclose(w, flows[:1].float().expand_as(w), atol=1e-3)
    assert (m.sum((2, 3)) == 0).any() and (m[:, 0].sum((1, 2)) > 0).all()


def test_refine_gauss_improves_observed_pixels():
    f = GaussianField(2, (128, 128), 10, False, True)
    g = torch.Generator().manual_seed(0)
    p = torch.stack([f.make(torch.rand(50, 2, generator=g) * 128, 3.0, torch.randn(50, generator=g))] * 6)
    truth = f.render_many(p)
    start = p + 0.2 * torch.randn(p.shape, generator=g)
    mask = (torch.rand(truth.shape, generator=g) < 0.3).float()
    rec = refine_gauss(start, 0.0, 0.0, truth, mask, torch.arange(6), f, _args(), "cpu")
    assert ((rec - truth) ** 2 * mask).sum() < 0.7 * ((f.render_many(start) - truth) ** 2 * mask).sum()


def test_time_features_scale_with_length():
    assert [time_freqs(T) for T in (6, 21, 41, 81, 161)] == [6, 6, 7, 8, 9]
    assert DeformGRU(n_freq_t=8)(torch.rand(4, 2), torch.linspace(0, 1, 81), torch.arange(3)).shape == (3, 4, 6)
