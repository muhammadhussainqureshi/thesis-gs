"""Self-induced transport prior for 2D vorticity.

In a 2D incompressible flow the velocity is a closed-form function of the vorticity (Biot-Savart: -Lap psi = w,
u = (d psi/dy, -d psi/dx)), and vorticity is carried by that velocity. The prior asks that every frame, moved for
one frame interval with the velocity it induces itself, matches the next frame, and the same backwards in time.
It uses incompressibility and the frame interval only: not the viscosity, not the forcing, not the Reynolds
number. It acts on the rendered field, so it applies unchanged to Gaussians and to a pixel grid.
Axis 0 is x, axis 1 is y, periodic box of side 2 pi (the InverseBench convention)."""
import math

import torch


def induced_velocity(w):
    """w (B, H, W) physical vorticity -> velocities (u, v) along axes 0 and 1, each (B, H, W)."""
    H, W = w.shape[-2:]
    kx = torch.fft.fftfreq(H, 1.0 / H, device=w.device, dtype=w.dtype)[:, None]
    ky = torch.fft.rfftfreq(W, 1.0 / W, device=w.device, dtype=w.dtype)[None]
    k2 = kx ** 2 + ky ** 2
    psi = torch.fft.rfft2(w) * torch.where(k2 > 0, 1.0 / k2.clamp(min=1.0), torch.zeros_like(k2))
    # the derivative of a Nyquist mode is not real: drop it
    kx = torch.where(kx.abs() == H // 2, torch.zeros_like(kx), kx)
    ky = torch.where(ky.abs() == W // 2, torch.zeros_like(ky), ky)
    return torch.fft.irfft2(1j * ky * psi, s=(H, W)), torch.fft.irfft2(-1j * kx * psi, s=(H, W))


def _sample(f, x, y, cubic):
    """Periodic interpolation of f (B, C, H, W) at index coordinates x (axis 0), y (axis 1), each (B, H, W):
    bilinear, or Catmull-Rom cubic. (torch's grid_sample(mode='bicubic') uses the kernel with a = -0.75, which does
    not reproduce linear functions and biases the prior.)"""
    B, C, H, W = f.shape
    x0, y0 = torch.floor(x), torch.floor(y)

    def weights(t):
        if not cubic:
            return [(0, 1 - t), (1, t)]
        return [(-1, ((-0.5 * t + 1) * t - 0.5) * t), (0, (1.5 * t - 2.5) * t * t + 1),
                (1, ((-1.5 * t + 2) * t + 0.5) * t), (2, (0.5 * t - 0.5) * t * t)]

    xi, yi, flat, out = x0.long(), y0.long(), f.reshape(B, C, H * W), 0.0
    wy = weights(y - y0)
    for i, wx in weights(x - x0):
        row = torch.remainder(xi + i, H) * W
        for j, w in wy:
            idx = (row + torch.remainder(yi + j, W)).view(B, 1, -1).expand(B, C, -1)
            out = out + flat.gather(2, idx).view(B, C, H, W) * (wx * w)[:, None]
    return out


def advect(w, u, v, dt):
    """Semi-Lagrangian step: w (B, H, W) carried for time dt by (u, v), midpoint backtrace, cubic sampling."""
    B, H, W = w.shape
    X, Y = torch.meshgrid(torch.arange(H, device=w.device, dtype=w.dtype),
                          torch.arange(W, device=w.device, dtype=w.dtype), indexing="ij")
    cx, cy = dt * H / (2 * math.pi), dt * W / (2 * math.pi)
    vel = torch.stack([u, v], 1)
    mid = _sample(vel, X - 0.5 * cx * u, Y - 0.5 * cy * v, False)
    return _sample(w[:, None], X - cx * mid[:, 0], Y - cy * mid[:, 1], True)[:, 0]


def transport_loss(w0, w1, dt, scale=10.0):
    """Mean squared mismatch between consecutive frames (B, H, W) after self-induced transport, forward and
    backward. Frames are normalised vorticity (physical / scale); the loss is in normalised units."""
    u0, v0 = induced_velocity(w0 * scale)
    u1, v1 = induced_velocity(w1 * scale)
    return 0.5 * ((advect(w0, u0, v0, dt) - w1) ** 2).mean() + 0.5 * ((advect(w1, u1, v1, -dt) - w0) ** 2).mean()


@torch.no_grad()
def transport_interp(rec, train_idx, dt, scale=10.0):
    """Non-learned baseline: each non-training frame is the time-weighted average of its two neighbouring training
    frames, each carried to that time by the mean of the velocities the two neighbours induce."""
    out, tr = rec.clone(), sorted(train_idx)
    for k in range(rec.shape[0]):
        if k in tr or k < tr[0] or k > tr[-1]:
            continue
        a, b = [j for j in tr if j < k][-1], [j for j in tr if j > k][0]
        (ua, va), (ub, vb) = (induced_velocity(rec[j:j + 1] * scale) for j in (a, b))
        u, v, wgt = (ua + ub) / 2, (va + vb) / 2, (k - a) / (b - a)
        out[k] = (1 - wgt) * advect(rec[a:a + 1], u, v, (k - a) * dt)[0] + \
            wgt * advect(rec[b:b + 1], u, v, -(b - k) * dt)[0]
    return out
