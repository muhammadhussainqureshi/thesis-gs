"""Train a neural operator (operators.py) on many flows, test it on flows it has never seen, then refine its output on
each test flow with the same data term and priors as the per-flow models.

Training: flows rolled out from InverseBench's training set, fully known, so the loss covers all pixels. The input is
what a test flow offers: a few pixels per frame, and hidden frames without any. Test: the 10 official flows with
exactly the pixels, hidden frames and metrics of ns4d.py, plus held-out flows for tighter error bars.

Refinement: start from the operator's output (pixels, or Gaussians per frame) and minimise the misfit on the observed
pixels + a prior. The prior's weight is chosen per flow on frames 8 and 16, which are then hidden from the operator
too; the reported run gives them back. Test frames are never used."""
import argparse
import hashlib
import json
import math
import os
import time

import numpy as np
import torch

from .gaussians import GaussianField
from .ns4d import energy_spectrum, observe, score, train_grid
from .ns_data import ns_sequences, ns_training_flows
from .operators import OpNet
from .transport import transport_loss
from .utils import cosine_lr, ensure_inversebench, log

# prior -> weights tried on the validation frames; 0 = observed pixels only
REFINE = {("grid", "smooth"): [0.0, 0.001, 0.01, 0.1], ("grid", "transport"): [0.3, 1.0, 3.0, 10.0],
          ("gauss", "smooth"): [0.0, 0.1, 1.0], ("gauss", "transport"): [0.3, 1.0, 3.0, 10.0]}


def make_field(args, dev):
    return GaussianField(2, (128, 128), h=args.window, nonneg=False, wrap=True, device=dev)


def decode(net, field, obs, mask, frames=None):
    """-> (pixels (B, F, H, W), Gaussian parameters or None)."""
    y = net(obs, mask, frames)
    if net.output == "grid":
        return y, None
    B, F, N, P = y.shape
    return field.render_many(y.reshape(B * F, N, P)).view(B, F, *field.grid), y


def training_batch(flows, args, gen, dev):
    """Random flows, shifted by symmetries of the problem (any shift in x, a quarter period in y: the forcing is
    cos(4 y)), with random pixels and hidden frames: half the time the test pattern, else random ones."""
    n, T = flows.shape[:2]
    idx = torch.randint(n, (args.op_batch,), generator=gen)
    w = flows[idx].to(dev, torch.float32)
    sh = torch.randint(128, (args.op_batch, 2), generator=gen)
    w = torch.stack([torch.roll(w[b], (int(sh[b, 0]), int(sh[b, 1]) // 32 * 32), (1, 2)) for b in range(len(w))])
    mask = (torch.rand(w.shape, device=dev) < args.op_ratio).float()
    keep = torch.ones(len(w), T, device=dev)
    for b in range(len(w)):
        if torch.rand((), generator=gen) < 0.5:
            keep[b, 2::4] = 0
        else:
            keep[b, 1:-1] = (torch.rand(T - 2, generator=gen) > 0.25).float().to(dev)
    return w, mask * keep[:, :, None, None]


def config_id(args):
    names = ["op_spatial", "op_temporal", "op_output", "op_width", "op_layers", "op_flows", "op_steps", "op_batch",
             "op_decode", "op_lr", "op_ratio", "frames", "frame_dt", "seeds"]
    return hashlib.sha1(json.dumps({k: getattr(args, k) for k in names}, sort_keys=True).encode()).hexdigest()[:12]


def train_operator(args, flows, out, seed, dev):
    """Adam, warm-up and cosine schedule, exponential moving average of the weights (used for testing).
    ckpt.pt is written every 10 minutes and continued if it belongs to the same settings."""
    torch.manual_seed(seed)
    net = OpNet(args.op_spatial, args.op_temporal, args.op_output, args.op_width, args.op_layers).to(dev)
    log(f"[ns_operator] {args.op_spatial} + {args.op_temporal} -> {args.op_output}: "
        f"{sum(p.numel() for p in net.parameters())} parameters, {len(flows)} flows, {args.op_steps} steps")
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), lr=args.op_lr, weight_decay=1e-4)
    for g in opt.param_groups:
        g["base_lr"] = args.op_lr
    gen, field = torch.Generator().manual_seed(seed), make_field(args, dev)
    path, cid, start, hist, spent = os.path.join(out, "ckpt.pt"), config_id(args), 0, [], 0.0
    if os.path.exists(path):
        c = torch.load(path, map_location=dev, weights_only=False)
        if c["config"] == cid:
            net.load_state_dict(c["net"])
            opt.load_state_dict(c["opt"])
            ema, start, hist, spent = c["ema"], c["step"], c["hist"], c["spent"]
            gen.set_state(c["gen"].cpu())
            log(f"[ns_operator] continuing from step {start}")
        else:
            log("[ns_operator] the checkpoint here has other settings: training starts again")
    T, t0, last, run = flows.shape[1], time.time(), time.time(), []

    def save(step):
        torch.save({"config": cid, "net": net.state_dict(), "ema": ema, "opt": opt.state_dict(), "step": step,
                    "hist": hist, "gen": gen.get_state(), "spent": spent + time.time() - t0,
                    "args": {k: v for k, v in vars(args).items() if k.startswith("op_")}}, path + ".tmp")
        os.replace(path + ".tmp", path)

    for it in range(start + 1, args.op_steps + 1):
        w, mask = training_batch(flows, args, gen, dev)
        fr = torch.randperm(T, generator=gen)[:args.op_decode].to(dev)
        pred, _ = decode(net, field, w, mask, fr)
        loss = ((pred - w[:, fr]) ** 2).mean((1, 2, 3)).div((w ** 2).mean((1, 2, 3))).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        cosine_lr(opt, None, it, args.op_steps)
        for g in opt.param_groups:
            g["lr"] *= min(1.0, it / min(500, max(args.op_steps // 10, 1)))
        opt.step()
        decay = min(0.999, (1 + it) / (10 + it))
        with torch.no_grad():
            for k, v in net.state_dict().items():
                ema[k].lerp_(v, 1 - decay) if v.is_floating_point() else ema[k].copy_(v)
        run.append(loss.detach())
        if it % max(args.op_steps // 80, 1) == 0 or it == args.op_steps:
            m = float(torch.stack(run).mean())
            assert math.isfinite(m), "the loss is not finite"
            hist.append({"step": it, "loss": m, "s_per_step": (time.time() - t0) / (it - start)})
            log(f"    step {it:6d}  relative squared error {m:.4f}  ({hist[-1]['s_per_step']:.2f} s/step)")
            run = []
        if time.time() - last > 600:
            save(it)
            last = time.time()
        if args.op_max_hours and time.time() - t0 > args.op_max_hours * 3600 and it < args.op_steps:
            save(it)
            log(f"[ns_operator] time limit: stopped at step {it} of {args.op_steps}; start again to continue")
            raise SystemExit(3)
    save(args.op_steps)
    total = spent + time.time() - t0
    net.load_state_dict(ema)
    return net.eval(), hist, total


def refine_gauss(p0, lam, tr, obs, mask, train_idx, field, args, dev):
    """Free Gaussians per frame, started from the operator's: data term + smoothness in time or transport."""
    T = p0.shape[0]
    unit = torch.tensor([8.0, 8.0, 1, 1, 1, 1], device=dev)                   # positions in units of 8 px, as in ns4d
    q = (p0 / unit).clone().requires_grad_(True)
    opt = torch.optim.Adam([{"params": [q], "lr": 2e-3, "base_lr": 2e-3}])
    for it in range(1, args.op_refine_iters + 1):
        b = train_idx[torch.randint(len(train_idx), (min(4, len(train_idx)),), device=dev)]
        k = torch.randint(T - 1, (args.transport_pairs,), device=dev) if tr else b[:0]
        uniq, inv = torch.unique(torch.cat([b, k, k + 1]), return_inverse=True)
        w = field.render_many(q[uniq] * unit)[inv]
        m = mask[b]
        loss = (((w[:len(b)] - obs[b]) ** 2) * m).sum() / m.sum().clamp(min=1)
        if lam:
            loss = loss + lam * ((q[1:] - q[:-1]) ** 2).mean()
        if tr:
            n = len(b)
            loss = loss + tr * transport_loss(w[n:n + len(k)], w[n + len(k):], args.frame_dt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        cosine_lr(opt, None, it, args.op_refine_iters)
    with torch.no_grad():
        return torch.cat([field.render_many(c) for c in (q * unit).split(4)])


def frame_split(T, val):
    test = list(range(2, T, 4))
    val = [k for k in val if k < T and k not in test]
    train = [k for k in range(T) if k not in set(test) | set(val)]
    return train, val, test, {k: "test" if k in test else "val" if k in val else "train" for k in range(T)}


@torch.no_grad()
def predict(net, field, obs, mask, train):
    """The operator's output for one flow, given only the training frames' pixels."""
    keep = torch.zeros_like(mask)
    keep[train] = 1
    m = (mask * keep)[None]
    T = obs.shape[0]
    if T <= 32:
        rec, p = decode(net, field, obs[None], m)
        return rec[0], None if p is None else p[0]
    parts = [decode(net, field, obs[None], m, torch.arange(k, min(k + 21, T), device=obs.device))
             for k in range(0, T, 21)]
    return torch.cat([r[0] for r, _ in parts]), None if parts[0][1] is None else torch.cat([p[0] for _, p in parts])


def refine(net, field, prior, seq_obs, args, dev, si, seed):
    """Choose the weight on the validation frames, then the final run. -> (reconstruction, weight)."""
    seq, obs, mask = seq_obs
    T, (train, val, _, _) = len(seq), frame_split(len(seq), [8, 16] if len(seq) > 16 else [4])
    weights = REFINE[(net.output, prior)]

    def fit(frames, wgt):
        idx = torch.tensor(frames, device=dev)
        rec, p = predict(net, field, obs, mask, frames)
        lam, tr = (0.0, wgt) if prior == "transport" else (wgt, 0.0)
        torch.manual_seed(si + 1000 * seed)
        if net.output == "grid":
            a = argparse.Namespace(**{**vars(args), "iters": args.op_refine_iters})
            return train_grid(lam, tr, seed, si, obs, mask, idx, a, dev, init=rec)
        return refine_gauss(p, lam, tr, obs, mask, idx, field, args, dev)

    # validation uses the OBSERVED pixels of frames 8 and 16 only: nothing else would be known in practice
    err = [float((((fit(train, w)[val] - obs[val]) ** 2) * mask[val]).sum() / mask[val].sum()) for w in weights]
    best = weights[int(np.argmin(err))]
    log(f"    flow {si}, {prior}: validation error by weight {dict(zip(weights, np.round(err, 6)))} -> {best}")
    return fit(sorted(train + val), best), best


def run_ns_operator(args):
    import pandas as pd
    out, dev = os.path.join(args.out, "ns_operator"), args.device
    os.makedirs(out, exist_ok=True)
    ensure_inversebench(args.ib_dir)
    flows = ns_training_flows(args, dev)
    if args.op_data_only:
        log(f"[ns_operator] training flows ready: {tuple(flows.shape)}")
        return None
    seed = (args.seeds or [0])[0]
    heldout, flows = flows[args.op_flows:], flows[:args.op_flows]
    if dev.startswith("cuda") and torch.cuda.mem_get_info()[0] > 4 * flows.numel() * 2:
        flows = flows.to(dev)
    net, hist, train_s = train_operator(args, flows, out, seed, dev)
    del flows
    pd.DataFrame(hist).to_csv(os.path.join(out, "training.csv"), index=False)
    field = make_field(args, dev)
    n_net = sum(p.numel() for p in net.parameters())
    base = f"op_{args.op_spatial}_{args.op_temporal}_{args.op_output}"
    rows, frame_rows, spec_rows = [], [], []

    def record(rec, seq, mask, split, key, t):
        train, val, test, ftype = split
        spec_gt = np.mean([energy_spectrum(seq[k]) for k in test], 0)
        res, fr, sp = score(rec, seq, mask, train, val, test, ftype, spec_gt, key, args.frame_dt)
        rows.append({**key, **res, "net_params": n_net, "time_s": round(t, 1), "train_hours": round(train_s / 3600, 2)})
        frame_rows.extend(fr)
        spec_rows.extend(sp)
        for name, r in (("results", rows), ("per_frame", frame_rows), ("spectra", spec_rows)):
            pd.DataFrame(r).to_csv(os.path.join(out, f"{name}.csv"), index=False)
        return res["heldout_frames_psnr"]

    for i, setting in enumerate(args.op_eval):
        ratio, T, re, noise = (float(x) for x in setting.split(":"))
        a = argparse.Namespace(**{**vars(args), "frames": int(T), "reynolds": re, "ns_noise": noise})
        os.makedirs(os.path.join(args.out, "ns4d"), exist_ok=True)            # the cache of the test flows lives there
        tests = [("official", k, s) for k, s in enumerate(ns_sequences(a, dev))]
        if i == 0:
            tests += [("heldout", 1000 + k, s.to(dev, torch.float32)) for k, s in enumerate(heldout)]
        psnrs = {}
        for name, si, seq in tests:
            split = frame_split(len(seq), [])
            mask, obs = observe(seq, si, ratio, a, dev)
            key = dict(obs_ratio=ratio, sample=si, test_set=name, deform=base, temporal_reg=0.0, transport_reg=0.0,
                       seed=seed, frames=len(seq), reynolds=re, ns_noise=noise)
            t0 = time.time()
            rec, _ = predict(net, field, obs, mask, split[0])
            psnrs.setdefault((name, "operator"), []).append(record(rec, seq, mask, split, key, time.time() - t0))
            if i == 0 and name == "official":
                for prior in ("smooth", "transport"):
                    t0 = time.time()
                    rec, w = refine(net, field, prior, (seq, obs, mask), a, dev, si, seed)
                    k = {**key, "deform": f"{base}_refined", ("transport_reg" if prior == "transport" else "temporal_reg"): w,
                         "prior": prior}
                    psnrs.setdefault((name, f"refined, {prior}"), []).append(
                        record(rec, seq, mask, split, k, time.time() - t0))
        for (name, what), v in psnrs.items():
            log(f"[ns_operator] {setting} {name:8s} {what:20s} test PSNR {np.mean(v):.2f} dB ({len(v)} flows)")
    return rows
