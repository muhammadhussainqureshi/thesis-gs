"""Checks for the additions of Dec 21: transport prior, FR-Mamba-style deformation, flow grid, prior factorial."""
import math

import pandas as pd
import torch

from thesis_gs import ssm
from thesis_gs.deform import DeformFRMamba, DeformGRU
from thesis_gs.ns4d import choose_lambda
from thesis_gs.scatter import choose_arms
from thesis_gs.transport import advect, induced_velocity, transport_interp, transport_loss


def _grid(n=64):
    t = torch.arange(n, dtype=torch.float64) * 2 * math.pi / n
    return torch.meshgrid(t, t, indexing="ij")


def test_induced_velocity_closed_form():
    x, y = _grid()
    # psi = sin(2x) cos(3y): w = -Lap psi = 13 psi, u = psi_y, v = -psi_x
    w = 13 * torch.sin(2 * x) * torch.cos(3 * y)
    u, v = induced_velocity(w[None])
    assert torch.allclose(u[0], -3 * torch.sin(2 * x) * torch.sin(3 * y), atol=1e-10)
    assert torch.allclose(v[0], -2 * torch.cos(2 * x) * torch.cos(3 * y), atol=1e-10)


def test_advect_uniform_flow_and_direction():
    x, y = _grid()
    f = torch.sin(x) + torch.cos(2 * y)
    one = torch.ones_like(f)[None]
    out = advect(f[None], 0.7 * one, -0.4 * one, 0.3)[0]
    assert torch.allclose(out, torch.sin(x - 0.21) + torch.cos(2 * (y + 0.12)), atol=2e-3)


def test_steady_flow_has_no_transport_residual_and_gradients_flow():
    x, y = _grid()
    w = (torch.sin(2 * x) * torch.cos(2 * y))[None].requires_grad_(True)       # w proportional to psi: steady
    assert transport_loss(w, w, 0.05).item() < 1e-6
    loss = transport_loss(w, w.detach() * 0.5, 0.05)
    loss.backward()
    assert w.grad.abs().max() > 0


def test_transport_interp_keeps_training_frames():
    torch.manual_seed(0)
    x, y = _grid(32)
    rec = torch.stack([torch.sin(x + 0.1 * k) * torch.cos(y) for k in range(5)]).float()
    out = transport_interp(rec, [0, 1, 3, 4], 0.05)
    assert torch.equal(out[[0, 1, 3, 4]], rec[[0, 1, 3, 4]]) and not torch.equal(out[2], rec[2])


def test_fr_mamba_size_and_spatial_coupling():
    n = lambda m: sum(p.numel() for p in m.parameters())                       # noqa: E731
    net = DeformFRMamba()
    assert abs(n(net) - n(DeformGRU())) / n(DeformGRU()) < 0.01
    torch.manual_seed(0)
    mu, t = torch.rand(40, 2), torch.linspace(0, 1, 5)
    with torch.no_grad():
        net.head.weight.normal_()
        mu2 = mu.clone()
        mu2[0] = (mu2[0] + 0.3) % 1
        before = net(mu, t, None, full=True)[:, 1:] - net(mu2, t, None, full=True)[:, 1:]
        assert before.abs().max() < 1e-6                                       # spectral weights start at zero
        for s in net.spec:
            s.normal_()
        after = net(mu, t, None, full=True)[:, 1:] - net(mu2, t, None, full=True)[:, 1:]
        assert after.abs().max() > 1e-4                                        # moving one Gaussian reaches others


def test_scans_agree():
    torch.manual_seed(0)
    a, b = torch.rand(3, 21, 4, 2), torch.randn(3, 21, 4, 2)
    assert torch.allclose(ssm.scan_sequential(a, b), ssm.scan_parallel(a, b), atol=1e-5)


def test_choose_arms_factorial(tmp_path):
    rows = [dict(method=m, sample=0, l1=l1, tv=tv, down=1, psnr=20 + l1 + 2 * tv - (l1 * tv > 0.05))
            for m in ("grid", "gaussians") for l1 in (0, 0.1, 0.3) for tv in (0, 0.1, 0.3)]
    p = tmp_path / "r.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    c = choose_arms(str(p))
    assert c["grid_none"] == (0, 0) and c["grid"] == (0.3, 0) and c["grid_tvonly"] == (0, 0.3)
    assert c["gaussians_tv"][0] > 0 and c["gaussians_tv"][1] > 0


def test_choose_lambda_separates_priors(tmp_path):
    rows = [dict(deform="mlp", sample=s, temporal_reg=lam, transport_reg=tr, val_frames_psnr=v)
            for s, lam, tr, v in [(0, .3, 0, 20), (0, 1, 0, 21), (0, 0, .1, 25), (0, 0, 1, 24),
                                  (1, .3, 0, 22), (1, 1, 0, 21), (1, 0, .1, 23), (1, 0, 1, 26)]]
    p = tmp_path / "r.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    assert choose_lambda(str(p), "mlp", sample=0) == (1, 0)
    assert choose_lambda(str(p), "mlp", sample=0, transport=True) == (0, .1)
    assert choose_lambda(str(p), "mlp", sample=1, transport=True) == (0, 1)


def test_transport_weight_chosen_across_two_tuning_files(tmp_path):
    """icml2_02 and icml2_02b split the weights over two files: the finals must see all of them, per flow."""
    import pandas as pd
    from thesis_gs.ns4d import choose_lambda
    row = lambda s, w, v: dict(deform="gru", sample=s, temporal_reg=0.0, transport_reg=w, val_frames_psnr=v)
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    pd.DataFrame([row(0, 0.3, 29.0), row(0, 1.0, 30.0), row(1, 0.3, 29.0), row(1, 1.0, 31.0)]).to_csv(a, index=False)
    pd.DataFrame([row(0, 3.0, 32.0), row(0, 10.0, 28.0), row(1, 3.0, 30.5), row(1, 10.0, 25.0)]).to_csv(b, index=False)
    assert choose_lambda([str(a), str(b)], "gru", sample=0, transport=True) == (0.0, 3.0)
    assert choose_lambda([str(a), str(b)], "gru", sample=1, transport=True) == (0.0, 1.0)


def test_final_configs_read_the_wide_tuning():
    import json
    import os
    root = os.path.join(os.path.dirname(__file__), "..", "configs")
    load = lambda n: {r["name"]: r["args"] for r in json.load(open(os.path.join(root, n)))["runs"]}
    wide, final = load("icml2_02b_transport_wide.json"), load("icml2_03_flow_final.json")
    for kind in ("gru", "mlp", "grid"):
        assert f"tune_{kind}_transport_wide" in wide
        assert f"TUNED/tune_{kind}_transport_wide/ns4d/results.csv" in final[f"final_{kind}_transport"]
        assert not any("wide" in x for x in final[f"final_{kind}_smooth"])
