"""Fractional-order state space block, after "Fractional-Order State Space Models with Learnable Memory Dynamics"
(OpenReview HepHYPmDSa, eqs. 9-19). The state follows a Caputo derivative of learnable order a in (0, 1]:

    D^a x = A x + B u,   y = C x + D u.

Convolution quadrature with the Tustin rule gives F_a(z) = (2 (1 - z) / (1 + z))^a = sum_j a_j z^j and the kernel
K(z) = C (F_a(z) I - dt^a A)^-1 dt^a B = sum_j K_j z^j. order=1.0 fixes a at exactly 1 (the bilinear S4D block):
the matched control, with the same weights, initialisation and learnable step sizes. Our own diagonal (S4D-style)
implementation, not the authors' code. The block is linear in time (not selective, unlike Mamba)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def frac_coeffs(alpha, L):
    """First L power-series coefficients a_j of (2 (1 - z) / (1 + z))^alpha; alpha: any shape -> (..., L).
    From g' (1 - z^2) = -2 alpha g:  (j+1) a_{j+1} = (j-1) a_{j-1} - 2 alpha a_j."""
    a = [2.0 ** alpha]
    for j in range(L - 1):
        prev = (j - 1) * a[j - 1] if j >= 1 else 0.0
        a.append((prev - 2 * alpha * a[j]) / (j + 1))
    return torch.stack(a, -1)


def frac_kernel(alpha, log_dt, A, CB, L, eta=16.0):
    """Kernel K_0..K_{L-1}, real, (H, L). alpha, log_dt: (H,); A, CB: (H, N) complex (one of each conjugate pair).
    Contour samples of the transfer function on |z| = r < 1 and an inverse FFT; double precision, M = 4 L samples,
    so the aliasing error is about e^-eta times the kernel M steps later."""
    M = 4 * L
    al = alpha.double()[:, None]
    dta = torch.exp(al * log_dt.double()[:, None])                          # dt^alpha
    k = torch.arange(M, device=A.device, dtype=torch.float64)
    z = torch.polar(torch.full_like(k, math.exp(-eta / M)), -2 * math.pi * k / M)
    Fz = torch.exp(al * torch.log(2 * (1 - z) / (1 + z))[None])             # (H, M)
    A, CB = A.to(torch.complex128), CB.to(torch.complex128)
    # the real kernel is mode + conjugate mode; the contour is symmetric, so taking 2 Re after the FFT is exact
    H = ((CB * dta)[:, :, None] / (Fz[:, None] - (dta * A)[:, :, None])).sum(1)
    K = torch.fft.ifft(H, dim=-1)[:, :L]
    n = torch.arange(L, device=A.device, dtype=torch.float64)
    return 2 * (K * torch.exp(eta * n / M)).real


def frac_kernel_direct(alpha, log_dt, A, CB, L):
    """Reference: the exact full-history recurrence (a_0 - dt^a A) x_n = dt^a B u_n - sum_j a_j x_{n-j}."""
    a = frac_coeffs(alpha.double(), L)[:, None]                             # (H, 1, L)
    dta = torch.exp(alpha.double() * log_dt.double())[:, None]
    S = a[..., 0] - dta * A.to(torch.complex128)
    x = []
    for n in range(L):
        h = sum(a[..., j] * x[n - j] for j in range(1, n + 1)) if n else 0.0
        x.append(((dta if n == 0 else 0.0) - h) / S)
    return 2 * (CB.to(torch.complex128)[..., None] * torch.stack(x, -1)).sum(1).real


class FracSSM(nn.Module):
    """H independent channels, (B, L, H) -> (B, L, H), causal. order=None: one learnable order per channel in
    (a_min, 1), starting at a_init; order=1.0: the integer control."""

    def __init__(self, H, d_state=16, order=None, a_min=0.1, a_init=0.5, dt_min=0.01, dt_max=1.0):
        super().__init__()
        n = d_state // 2
        self.order, self.a_min = order, a_min
        if order is None:
            s = (a_init - a_min) / (1 - a_min)
            self.theta = nn.Parameter(torch.full((H,), math.log(s / (1 - s))))
        self.log_dt = nn.Parameter(torch.rand(H) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        self.log_re = nn.Parameter(torch.full((H, n), math.log(0.5)))       # S4D-Lin: A_n = -1/2 + i pi n
        self.im = nn.Parameter(math.pi * torch.arange(n, dtype=torch.float32).repeat(H, 1))
        self.C = nn.Parameter(torch.randn(H, n, 2) * math.sqrt(0.5 / n))
        self.D = nn.Parameter(torch.ones(H))

    def alpha(self):
        if self.order is not None:
            return torch.full_like(self.log_dt, float(self.order))
        return self.a_min + (1 - self.a_min) * torch.sigmoid(self.theta)

    def kernel(self, L):
        A = torch.complex(-torch.exp(self.log_re), self.im)
        return frac_kernel(self.alpha(), self.log_dt, A, torch.view_as_complex(self.C), L).float()

    def forward(self, u):
        L = u.shape[1]
        K = self.kernel(L)
        y = torch.fft.irfft(torch.fft.rfft(u.transpose(1, 2), n=2 * L) * torch.fft.rfft(K, n=2 * L), n=2 * L)[..., :L]
        return y.transpose(1, 2) + self.D * u


class FracBlock(nn.Module):
    """The gated block of MambaBlock with the selective scan replaced by FracSSM."""

    def __init__(self, d_model, d_state=16, expand=2, d_conv=4, order=None):
        super().__init__()
        di = expand * d_model
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * di)
        self.conv = nn.Conv1d(di, di, d_conv, groups=di, padding=d_conv - 1)
        self.ssm = FracSSM(di, d_state, order)
        self.out_proj = nn.Linear(di, d_model)

    def forward(self, x):
        L = x.shape[1]
        u, z = self.in_proj(self.norm(x)).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :L].transpose(1, 2))
        return x + self.out_proj(self.ssm(u) * F.silu(z))
