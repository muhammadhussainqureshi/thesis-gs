"""Neural operators trained across many flows: sparse pixels of a vorticity sequence -> the whole sequence.

One network, three independent choices, so that each can be changed alone:
  spatial   'fourier' : spectral convolution on the lowest modes (FNO style);
            'scan4'   : Mamba scans in four directions (rows and columns, both ways), averaged so that a token's own
                        contribution is not counted four times. Inspired by GeoMaNO (arXiv 2505.12020); it is NOT that
                        model: no public code was found and the published benchmark has not been reproduced.
  temporal  'conv', 'mamba', 'frac' (fractional order, learned), 'frac1' (the same layer, order fixed at 1).
            Always run forwards and backwards in time: a hidden frame must see both neighbours.
            fourier + mamba is our version of the FR-Mamba idea (arXiv 2505.16083).
  output    'grid' (pixels) or 'gauss' (2D Gaussians per latent cell and frame, rendered).
Nothing depends on the number of frames, so a model trained on 21 frames also runs on 161."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .frac import FracBlock
from .ssm import MambaBlock

SPATIAL, TEMPORAL, OUTPUT = ("fourier", "scan4"), ("conv", "mamba", "frac", "frac1"), ("grid", "gauss")


def blur(x, sigma):
    """Periodic Gaussian blur of (B, C, H, W)."""
    r = int(math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = (k / k.sum()).view(1, 1, -1)
    B, C, H, W = x.shape
    x = x.reshape(B * C, 1, H, W)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="circular"), k[:, :, None])
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="circular"), k[..., None])
    return x.view(B, C, H, W)


def input_features(obs, mask):
    """obs, mask (B, T, H, W) -> (B T, 7, H, W): observed values, mask, two normalised blurs of the observed values
    (a crude interpolation at two widths), whether the frame has any data, and the phase of the forcing cos(4 y)."""
    B, T, H, W = obs.shape
    x, m = (obs * mask).reshape(B * T, 1, H, W), mask.reshape(B * T, 1, H, W)
    f = [x, m]
    for s in (2.0, 6.0):
        den = blur(m, s)
        f.append(blur(x, s) / (den + 1e-3))
    f.append((m.sum((2, 3), keepdim=True) > 0).to(x.dtype).expand_as(x))
    y = 2 * math.pi * torch.arange(W, device=x.device, dtype=x.dtype) / W
    f += [torch.cos(4 * y).expand_as(x), torch.sin(4 * y).expand_as(x)]
    return torch.cat(f, 1)


class SpectralConv(nn.Module):
    """Learned complex weights on the lowest modes; channels mix inside groups (a full matrix per mode is wasteful)."""

    def __init__(self, d, modes=12, groups=8):
        super().__init__()
        self.m, self.g = modes, groups
        self.w = nn.Parameter(torch.randn(2 * modes, modes, groups, d // groups, d // groups, 2) / d)
        self.local = nn.Conv2d(d, d, 1)

    def forward(self, x):                                                     # (B, d, H, W)
        B, d, H, W = x.shape
        m = min(self.m, H // 2, W // 2)
        fx = torch.fft.rfft2(x, norm="ortho").view(B, self.g, d // self.g, H, W // 2 + 1)
        w = torch.view_as_complex(self.w)
        out = torch.zeros_like(fx)
        out[..., :m, :m] = torch.einsum("bgixy,xygij->bgjxy", fx[..., :m, :m], w[:m, :m])
        out[..., -m:, :m] = torch.einsum("bgixy,xygij->bgjxy", fx[..., -m:, :m], w[-m:, :m])
        return torch.fft.irfft2(out.view(B, d, H, W // 2 + 1), s=(H, W), norm="ortho") + self.local(x)


class Scan4(nn.Module):
    """Mean of four directional Mamba scans over the rows and columns."""

    def __init__(self, d):
        super().__init__()
        self.blocks = nn.ModuleList([MambaBlock(d, d_state=8, expand=1, parallel=False) for _ in range(4)])

    def forward(self, x):                                                     # (B, d, H, W)
        B, d, H, W = x.shape
        rows, cols = x.permute(0, 2, 3, 1).reshape(B * H, W, d), x.permute(0, 3, 2, 1).reshape(B * W, H, d)
        out = 0.0
        for i, (s, shape, back) in enumerate(((rows, (B, H, W, d), (0, 3, 1, 2)), (cols, (B, W, H, d), (0, 3, 2, 1)))):
            f = self.blocks[2 * i](s) - s                                      # the block adds its input itself
            b = torch.flip(self.blocks[2 * i + 1](torch.flip(s, [1])), [1]) - s
            out = out + (f + b).view(shape).permute(back)
        return out / 4


class TimeConv(nn.Module):
    def __init__(self, d, k=5):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.dw = nn.Conv1d(d, d, k, groups=d, padding=k // 2)
        self.pw = nn.Linear(d, d)

    def forward(self, h):
        return h + self.pw(F.silu(self.dw(self.norm(h).transpose(1, 2)).transpose(1, 2)))


class TimeMixer(nn.Module):
    """(B, T, d) -> (B, T, d); recurrent kinds are the sum of a forward and a backward pass."""

    def __init__(self, d, kind):
        super().__init__()
        make = {"conv": lambda: TimeConv(d),
                "mamba": lambda: MambaBlock(d, d_state=8, expand=1, parallel=False),
                "frac": lambda: FracBlock(d, expand=1), "frac1": lambda: FracBlock(d, expand=1, order=1.0)}[kind]
        self.fwd, self.bwd = make(), (None if kind == "conv" else make())

    def forward(self, h):
        out = self.fwd(h)
        if self.bwd is not None:
            out = out + torch.flip(self.bwd(torch.flip(h, [1])), [1]) - h
        return out


def run(block, x):
    """Mamba's loop over the sequence stores every step: recompute it in the backward pass, or it needs > 16 GB."""
    if torch.is_grad_enabled() and any(isinstance(m, MambaBlock) for m in block.modules()):
        return checkpoint(block, x, use_reentrant=False)
    return block(x)


class OpNet(nn.Module):
    def __init__(self, spatial="fourier", temporal="mamba", output="grid", d=64, layers=4, patch=4, per_cell=2,
                 modes=12):
        super().__init__()
        assert spatial in SPATIAL and temporal in TEMPORAL and output in OUTPUT
        self.output, self.patch, self.per_cell = output, patch, per_cell
        self.enc = nn.Sequential(nn.PixelUnshuffle(patch), nn.Conv2d(7 * patch ** 2, d, 1), nn.SiLU(),
                                 nn.Conv2d(d, d, 3, padding=1, padding_mode="circular"))
        self.space = nn.ModuleList([SpectralConv(d, modes) if spatial == "fourier" else Scan4(d) for _ in range(layers)])
        self.time = nn.ModuleList([TimeMixer(d, temporal) for _ in range(layers)])
        self.n1 = nn.ModuleList([nn.GroupNorm(1, d) for _ in range(layers)])
        self.n2 = nn.ModuleList([nn.GroupNorm(1, d) for _ in range(layers)])
        self.mlp = nn.ModuleList([nn.Sequential(nn.Conv2d(d, 2 * d, 1), nn.SiLU(), nn.Conv2d(2 * d, d, 1))
                                  for _ in range(layers)])
        self.n3 = nn.GroupNorm(1, d)
        if output == "grid":
            self.head = nn.Sequential(nn.Conv2d(d, 16 * patch ** 2, 1), nn.PixelShuffle(patch), nn.SiLU(),
                                      nn.Conv2d(16, 16, 3, padding=1, padding_mode="circular"), nn.SiLU(),
                                      nn.Conv2d(16, 1, 3, padding=1, padding_mode="circular"))
        else:
            self.head = nn.Conv2d(d, 6 * per_cell, 1)
            nn.init.normal_(self.head.weight, std=1e-3)
            nn.init.zeros_(self.head.bias)

    def forward(self, obs, mask, frames=None):
        """obs, mask (B, T, H, W); frames: indices of the frames to decode (default all).
        -> pixels (B, F, H, W), or Gaussian parameters (B, F, N, 6) in GaussianField's 2D layout."""
        B, T, H, W = obs.shape
        h = self.enc(input_features(obs, mask))
        d, Hc, Wc = h.shape[1:]
        for space, time, n1, n2, mlp in zip(self.space, self.time, self.n1, self.n2, self.mlp):
            h = h + run(space, n1(h))
            s = h.view(B, T, d, Hc * Wc).permute(0, 3, 1, 2).reshape(B * Hc * Wc, T, d)
            h = run(time, s).view(B, Hc * Wc, T, d).permute(0, 2, 3, 1).reshape(B * T, d, Hc, Wc)
            h = h + mlp(n2(h))
        h = self.n3(h)
        if frames is not None:
            h = h.view(B, T, d, Hc, Wc)[:, frames].flatten(0, 1)
        nf = h.shape[0] // B
        y = self.head(h)
        if self.output == "grid":
            return y.view(B, nf, H, W)
        return self._gaussians(y, Hc, Wc).view(B, nf, -1, 6)

    def _gaussians(self, y, Hc, Wc):
        """Per cell: per_cell Gaussians spread inside it, moved by at most two cells, base width half a cell."""
        F_, P, K = y.shape[0], self.patch, self.per_cell
        y = y.view(F_, K, 6, Hc, Wc).permute(0, 3, 4, 1, 2)                   # (F, Hc, Wc, K, 6)
        gx, gy = torch.meshgrid(torch.arange(Hc, device=y.device), torch.arange(Wc, device=y.device), indexing="ij")
        frac = (torch.arange(K, device=y.device) + 0.5) / K
        base = torch.stack([gx[..., None] + 0.5 + 0 * frac, gy[..., None] + frac], -1).to(y.dtype) * P - 0.5
        mu = base[None] + 2 * P * torch.tanh(y[..., :2])
        log_s = math.log(P / 2) + torch.tanh(y[..., 2:4])
        return torch.cat([mu, log_s, y[..., 4:5], y[..., 5:6]], -1).reshape(F_, -1, 6)
