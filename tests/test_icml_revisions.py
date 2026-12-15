"""Checks for the controls added for the ICML revision (advisor feedback, Dec 15)."""
import torch

from thesis_gs.deform import DeformGRU
from thesis_gs.gaussians import GaussianField
from thesis_gs.gmamba import GaussPointMamba
from thesis_gs.physics import Born3D
from thesis_gs.scatter import fit_grid_baseline, fit_scatter, n_schedule, total_variation
from thesis_gs.volumes import gaussian_blur3d

SHAPE = (8, 16, 16)


def _problem():
    torch.manual_seed(0)
    gt = torch.zeros(SHAPE)
    gt[2:6, 4:11, 5:12] = 1.0
    op = Born3D(SHAPE, 12, "cpu", transmitters=6)
    return gt, op, op(gt)


def _field():
    return GaussianField(3, SHAPE, h=3, nonneg=True)


def test_frozen_geometry_moves_only_amplitudes():
    gt, op, y = _problem()
    field = _field()
    init = fit_grid_baseline(gt, op, y, iters=30, l1=0.1)[0]
    g = torch.Generator().manual_seed(3)
    p0 = field.init_from_field(-torch.log1p(-init.clamp(0, 0.95)), 50, generator=g)
    p, _, r = fit_scatter(gt, field, "physics", op=op, y=y, n_init=50, n_max=50, iters=20, bounded=True,
                          init_field=init, seed=3, freeze_geometry=True, log_every=10 ** 9)
    assert r["n_gauss"] == 50                                       # no densification, no pruning
    assert torch.equal(p[:, :-1], p0[:, :-1])                       # geometry untouched
    assert not torch.allclose(p[:, -1], p0[:, -1])                  # amplitudes fitted


def test_amplitude_only_network():
    gt, op, y = _problem()
    field = _field()
    torch.manual_seed(0)
    net = GaussPointMamba(3, field.P, field.grid, mode="mlp", amp_only=True)
    p = field.init_uniform(40, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        net.head[-1].bias.fill_(0.5)                               # make the head non-zero
    q = net(p)
    assert torch.equal(q[:, :-1], p[:, :-1])
    assert not torch.allclose(q[:, -1], p[:, -1])
    # in a frozen fit nothing in p changes; only the network does
    init = fit_grid_baseline(gt, op, y, iters=30, l1=0.1)[0]
    g = torch.Generator().manual_seed(3)
    p0 = field.init_from_field(-torch.log1p(-init.clamp(0, 0.95)), 50, generator=g)
    net = GaussPointMamba(3, field.P, field.grid, mode="mlp", amp_only=True)
    w0 = net.head[-1].weight.detach().clone()
    p_eff, _, _ = fit_scatter(gt, field, "physics", op=op, y=y, n_init=50, n_max=50, iters=20, bounded=True,
                              init_field=init, seed=3, freeze_geometry=True, gnet=net, log_every=10 ** 9)
    assert torch.equal(p_eff[:, :-1], p0[:, :-1])
    assert not torch.equal(net.head[-1].weight, w0)


def test_gaussian_tv_changes_fit_and_lowers_tv():
    gt, op, y = _problem()
    field = _field()
    init = fit_grid_baseline(gt, op, y, iters=30, l1=0.1)[0]
    kw = dict(op=op, y=y, n_init=60, n_max=60, iters=60, bounded=True, init_field=init, seed=0,
              densify_every=0, log_every=10 ** 9)
    _, r0, _ = fit_scatter(gt, field, "physics", tv=0.0, **kw)
    _, r1, _ = fit_scatter(gt, field, "physics", tv=1.0, **kw)
    assert total_variation(r1) < total_variation(r0)


def test_coarse_grid_dof_and_bounds():
    gt, op, y = _problem()
    rec, r = fit_grid_baseline(gt, op, y, iters=10, down=2)
    assert r["n_params"] == 4 * 8 * 8 and rec.shape == gt.shape
    assert rec.min() >= 0 and rec.max() <= 1


def test_n_schedule_reaches_target():
    n_init, n_add, n_max = n_schedule(13455, 3000)
    assert n_max == 13455 and n_init + 7 * n_add >= 13455 and n_init + 6 * n_add < 13455


def test_bidirectional_gru_is_size_matched():
    n = lambda m: sum(p.numel() for p in m.parameters())           # noqa: E731
    uni, bi = n(DeformGRU(hidden=103)), n(DeformGRU(hidden=73, bidirectional=True))
    assert abs(bi - uni) / uni < 0.01


def test_blur_preserves_mass_and_smooths():
    v = torch.zeros(8, 16, 16)
    v[3:5, 6:10, 6:10] = 1.0
    b = gaussian_blur3d(v, 1.0)
    assert abs(b.sum() - v.sum()) / v.sum() < 1e-4                  # interior object: mass preserved
    assert total_variation(b) < total_variation(v)
