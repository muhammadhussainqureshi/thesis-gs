import math

import torch

from thesis_gs.deform import DeformFrac, DeformMamba
from thesis_gs.frac import FracSSM, frac_coeffs, frac_kernel, frac_kernel_direct


def _modes(H=4, n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.complex(-0.5 * torch.ones(H, n), math.pi * torch.arange(n).float().repeat(H, 1))
    CB = torch.complex(torch.randn(H, n, generator=g), torch.randn(H, n, generator=g))
    return torch.tensor([0.3, 0.5, 0.9, 1.0]), torch.log(torch.tensor([0.02, 0.1, 0.3, 0.9])), A, CB


def test_kernel_matches_full_history_recurrence():
    for L in (21, 161):
        a, dt, A, CB = _modes()
        K, R = frac_kernel(a, dt, A, CB, L), frac_kernel_direct(a, dt, A, CB, L)
        assert (K - R).abs().max() < 1e-4 * R.abs().max()


def test_order_one_is_the_bilinear_ssm():
    a, dt, A, CB = _modes()
    K = frac_kernel(torch.ones(4), dt, A, CB, 40)
    dtA = torch.exp(dt.double())[:, None] * A.to(torch.complex128)
    Ab, Bb = (1 + dtA / 2) / (1 - dtA / 2), torch.exp(dt.double())[:, None] / (1 - dtA / 2)
    h = torch.stack([Ab ** n for n in range(40)], -1) * Bb[..., None]
    pre = 2 * (CB[..., None] * h).sum(1).real                               # kernel of x_n = Ab x_{n-1} + Bb u_n
    ref = 0.5 * (pre + torch.nn.functional.pad(pre, (1, 0))[:, :-1])        # Tustin averages u_n and u_{n-1}
    assert (K - ref).abs().max() < 1e-4 * ref.abs().max()


def test_coefficients():
    c = frac_coeffs(torch.tensor([1.0, 0.5]).double(), 6)
    assert torch.allclose(c[0], torch.tensor([2.0, -4, 4, -4, 4, -4]).double())
    sq = torch.stack([sum(c[1, i] * c[1, n - i] for i in range(n + 1)) for n in range(6)])
    assert torch.allclose(sq, c[0])                                         # (F_{1/2})^2 = F_1


def test_layer_is_causal_and_trains():
    torch.manual_seed(0)
    m = FracSSM(6)
    u = torch.randn(2, 30, 6)
    v = u.clone()
    v[:, 20:] += 1
    assert torch.allclose(m(u)[:, :20], m(v)[:, :20], atol=1e-5)
    m(u).pow(2).mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters()) and m.theta.grad.abs().sum() > 0
    assert not hasattr(FracSSM(6, order=1.0), "theta")


def test_deform_size_and_shape():
    n = {k: sum(p.numel() for p in m.parameters()) for k, m in
         dict(mamba=DeformMamba(), frac=DeformFrac(), frac1=DeformFrac(order=1.0)).items()}
    print(n)
    assert abs(n["frac"] / n["mamba"] - 1) < 0.05
    out = DeformFrac()(torch.rand(10, 2), torch.linspace(0, 1, 21), None, full=True)
    assert out.shape == (21, 10, 6) and out.abs().max() == 0                # starts as "no motion"
