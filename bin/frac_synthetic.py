#!/usr/bin/env python3
"""Controlled test of the fractional memory layer before it is used on flows (after sec. 4 of OpenReview HepHYPmDSa).

One FracSSM channel learns a known causal memory from white-noise input, on short sequences only, and is scored on
longer ones. learned = learnable order; order1 = the same layer with the order fixed at 1 (control). Targets:
fractional integration of order d (psi_j = Gamma(j + d) / (Gamma(d) Gamma(j + 1))) and a mixture of three
exponentials (time constants 2, 8, 32 steps), for which the control has the right memory. The score is the expected
normalised squared error for white noise, computed from the learned kernel, so it has no sampling noise."""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from thesis_gs.frac import FracSSM


def target(name, L):
    j = torch.arange(L, dtype=torch.float64)
    if name == "exp_mix":
        return sum(torch.exp(-j / t) for t in (2, 8, 32)) / 3
    d = torch.tensor(float(name.split("_")[1]), dtype=torch.float64)
    return torch.exp(torch.lgamma(j + d) - torch.lgamma(d) - torch.lgamma(j + 1))


def nmse(m, name, L):
    with torch.no_grad():
        K = m.kernel(L).double().clone()
        K[:, 0] += m.D.double()
    psi, w = target(name, L), torch.arange(L, 0, -1, dtype=torch.float64)   # lag j occurs L - j times
    return ((w * (K - psi) ** 2).sum(-1) / (w * psi ** 2).sum()).numpy()


ap = argparse.ArgumentParser()
ap.add_argument("--out", default="outputs/frac_synthetic")
ap.add_argument("--seeds", type=int, default=8)
ap.add_argument("--steps", type=int, default=3000)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rows = []
for name in ("frac_0.2", "frac_0.4", "frac_0.6", "exp_mix"):
    for L in (21, 81):
        psi = target(name, L).float()
        for arm, order in (("learned", None), ("order1", 1.0)):
            torch.manual_seed(0)
            m = FracSSM(a.seeds, d_state=16, order=order)                   # one channel per seed
            opt = torch.optim.Adam(m.parameters(), lr=1e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, 1e-4)
            g = torch.Generator().manual_seed(1)
            U = torch.randn(1024, L, a.seeds, generator=g)
            Y = torch.fft.irfft(torch.fft.rfft(U, n=2 * L, dim=1) * torch.fft.rfft(psi, n=2 * L)[None, :, None],
                                n=2 * L, dim=1)[:, :L]
            for it in range(a.steps):
                i = torch.randint(1024, (64,), generator=g)
                loss = ((m(U[i]) - Y[i]) ** 2).mean((0, 1)).sum() / (Y ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sch.step()
            al = m.alpha().detach().numpy()
            for Le in (21, 81, 161, 322):
                if Le >= L:
                    rows += [dict(target=name, train_len=L, eval_len=Le, arm=arm, seed=s, nmse=float(e), order=float(al[s]))
                             for s, e in enumerate(nmse(m, name, Le))]
            print(name, L, arm, "done", flush=True)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(a.out, "results.csv"), index=False)
t = df.pivot_table(index=["target", "train_len", "eval_len"], columns="arm", values="nmse", aggfunc="median")
w = df.pivot_table(index=["target", "train_len", "eval_len", "seed"], columns="arm", values="nmse")
t["ratio_of_medians"] = t["order1"] / t["learned"]
t["learned_wins"] = (w["learned"] < w["order1"]).groupby(level=[0, 1, 2]).sum()
t["learned_order"] = df[df.arm == "learned"].groupby(["target", "train_len", "eval_len"])["order"].median()
t.to_csv(os.path.join(a.out, "summary.csv"))
print(t.to_string(float_format=lambda v: f"{v:.3g}"))
