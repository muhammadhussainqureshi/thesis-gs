"""4D Gaussian Splatting on Navier-Stokes: canonical Gaussians + deformation, training and evaluation.

Frames: every 4th frame from t=2 is held out (test); --val_frames moves further frames out of training for
choosing the smoothness weight (never the test frames). Several smoothness weights (--temporal_reg a b c) and
seeds (--seeds) can be run in one call; --lambda_from picks, per deformation, the weight with the best mean
validation PSNR in an earlier tuning run. Deformation 'interp' is the non-learned baseline: cubic interpolation
of the observed pixels in every training frame, linear interpolation in time for the other frames.

Outputs: results.csv (one row per flow x seed x deformation x weight), per_frame.csv (every frame: PSNR on all
pixels, on the observed pixels and on the unobserved pixels of training frames, enstrophy ratio), spectra.csv
(energy spectra on test frames), summary.csv, reconstructions.png."""
import os
import time

import numpy as np
import torch

from .deform import DeformFRMamba, DeformFrac, DeformGRU, DeformMLP, DeformMamba, StaticDeform, apply_deform, time_freqs
from .gaussians import GaussianField
from .metrics import psnr, rel_l2, ssim
from .ns_data import ns_sequences
from .transport import transport_interp, transport_loss
from .utils import cosine_lr, ensure_inversebench, log

NO_NET = ("static", "interp", "interp_tr")      # no weights to tune
PEAK = 2.0                                      # vorticity / 10 lies in about [-1, 1]


def psnr_region(x, gt, m):
    """PSNR (peak-to-peak 2) over the pixels where m == 1."""
    if m.sum().item() == 0:                     # no such pixels (e.g. unobserved pixels when 100% observed)
        return float("nan")
    mse = (((x - gt) ** 2) * m).sum().item() / m.sum().item()
    return float(10 * np.log10(PEAK ** 2 / max(mse, 1e-12)))


def energy_spectrum(w):
    """Radially averaged kinetic-energy spectrum of a 2D periodic vorticity field (H, W) on a 2pi box:
    E(k) = sum over the shell |k| ~ k of |w_hat|^2 / (2 |k|^2), k = 1 .. H/2."""
    H, W = w.shape
    wh = torch.fft.fft2(w.double()) / (H * W)
    kx = torch.fft.fftfreq(H, 1.0 / H, dtype=torch.float64, device=w.device)
    ky = torch.fft.fftfreq(W, 1.0 / W, dtype=torch.float64, device=w.device)
    k2 = kx[:, None] ** 2 + ky[None, :] ** 2
    e = (wh.abs() ** 2) / (2 * k2.clamp(min=1.0))
    shell = torch.round(k2.sqrt()).long()
    kmax = H // 2
    E = torch.zeros(kmax + 1, dtype=torch.float64, device=w.device).index_add(
        0, shell.clamp(max=kmax).flatten(), torch.where(shell <= kmax, e, 0.0).flatten())
    return E[1:].cpu().numpy()


def enstrophy(w):
    return 0.5 * float((w.double() ** 2).mean())


def choose_lambda(path, kind, sample=None, transport=False):
    """(smoothness, transport) weights with the highest mean validation PSNR for this deformation in a tuning
    results.csv; with `sample`, chosen on that flow's own validation frames only. transport=False looks only at
    runs without the transport prior, transport=True only at runs with it, so the two arms are tuned separately."""
    import pandas as pd
    paths = path if isinstance(path, (list, tuple)) else [path]
    df = pd.concat([pd.read_csv(q) for q in paths], ignore_index=True)   # tuning may be split over runs
    df = df[df["deform"] == kind]
    if "transport_reg" not in df:
        df = df.assign(transport_reg=0.0)
    df = df[(df["transport_reg"].fillna(0) > 0) == transport]
    if sample is not None:
        df = df[df["sample"] == sample]
    if df.empty or "val_frames_psnr" not in df:
        raise ValueError(f"no tuning rows with validation PSNR for '{kind}' in {path}")
    by = df.groupby(["temporal_reg", "transport_reg"])["val_frames_psnr"].mean()
    lam = tuple(float(v) for v in by.idxmax())
    log(f"[ns4d] {kind}{'' if sample is None else f', flow {sample}'}: validation PSNR by (smoothness, transport) weight "
        f"{by.round(3).to_dict()} -> chose {lam}")
    return lam


def interp_baseline(obs, mask, train_idx, T):
    """Cubic interpolation of the observed pixels per training frame (periodic: points within 16 px of an edge
    are copied across it), then linear interpolation in time for frames that are not training frames."""
    from scipy.interpolate import griddata
    H, W = obs.shape[1:]
    yy, xx = np.mgrid[0:H, 0:W]
    rec = {}
    for k in train_idx:
        m = mask[k].cpu().numpy() > 0
        pts = np.stack(np.nonzero(m), 1).astype(float)
        val = obs[k].cpu().numpy()[m]
        P, V = [pts], [val]
        for dy in (-H, 0, H):
            for dx in (-W, 0, W):
                if dy == 0 and dx == 0:
                    continue
                q = pts + [dy, dx]
                keep = (q[:, 0] > -16) & (q[:, 0] < H + 16) & (q[:, 1] > -16) & (q[:, 1] < W + 16)
                P.append(q[keep])
                V.append(val[keep])
        P, V = np.concatenate(P), np.concatenate(V)
        f = griddata(P, V, (yy, xx), method="cubic")
        if np.isnan(f).any():
            f[np.isnan(f)] = griddata(P, V, (yy[np.isnan(f)], xx[np.isnan(f)]), method="nearest")
        rec[k] = torch.from_numpy(f).float()
    tr = sorted(train_idx)
    out = []
    for k in range(T):
        if k in rec:
            out.append(rec[k])
            continue
        lo = [j for j in tr if j < k]
        hi = [j for j in tr if j > k]
        if lo and hi:
            a, b = lo[-1], hi[0]
            wgt = (k - a) / (b - a)
            out.append((1 - wgt) * rec[a] + wgt * rec[b])
        else:
            out.append(rec[(lo or hi)[-1 if lo else 0]])
    return torch.stack(out).to(obs.device)


def make_net(kind, args):
    ft = dict(n_freq_t=time_freqs(args.frames))
    return {"mlp": lambda: DeformMLP(width=args.mlp_width, **ft),
            "gru": lambda: DeformGRU(hidden=args.gru_hidden, **ft),
            "gru_bi": lambda: DeformGRU(hidden=args.gru_bi_hidden, bidirectional=True, **ft),
            "mamba": lambda: DeformMamba(**ft), "static": StaticDeform,
            "fr_mamba": lambda: DeformFRMamba(d_model=args.fr_d_model, **ft),
            "frac": lambda: DeformFrac(**ft), "frac1": lambda: DeformFrac(order=1.0, **ft),
            "mamba_bi": lambda: DeformMamba(bidirectional=True, **ft),
            "mamba_st": lambda: DeformMamba(spatial=True, **ft),
            "mamba_vel": lambda: DeformMamba(velocity=True, **ft),
            "mamba_st_vel": lambda: DeformMamba(spatial=True, velocity=True, **ft)}[kind]()


def observe(seq, si, ratio, args, dev):
    """The observations of flow si: a random mask with this share of pixels per frame, and the (noisy) values.
    One fixed seed per flow, so every method and the operator see the same pixels."""
    gen = torch.Generator(device=dev).manual_seed(500 + si)
    mask = (torch.rand(seq.shape, generator=gen, device=dev) < ratio).float()
    return mask, seq + args.ns_noise * torch.randn(seq.shape, generator=gen, device=dev)


def score(rec, seq, mask, train, val, test, ftype, spec_gt, key, frame_dt):
    """All metrics of one reconstruction: (summary dict, per-frame rows, spectrum rows)."""
    res, frame_rows = {}, []
    for name, idx in [("train_frames", train), ("val_frames", val), ("heldout_frames", test)]:
        if not idx:
            continue
        res[f"{name}_rel_l2"] = float(np.mean([rel_l2(rec[k], seq[k]) for k in idx]))
        res[f"{name}_psnr"] = float(np.mean([psnr(rec[k], seq[k], PEAK) for k in idx]))
        res[f"{name}_ssim"] = float(np.mean([ssim(rec[k], seq[k], PEAK) for k in idx]))
    # error split: observed pixels (training fit) / unobserved pixels of training frames
    res["train_obs_psnr"] = float(np.mean([psnr_region(rec[k], seq[k], mask[k]) for k in train]))
    res["train_unobs_psnr"] = float(np.mean([psnr_region(rec[k], seq[k], 1 - mask[k]) for k in train]))
    for k in range(seq.shape[0]):
        tr = ftype[k] == "train"
        frame_rows.append({**key, "frame": k, "frame_type": ftype[k], "psnr_all": psnr(rec[k], seq[k], PEAK),
                           "psnr_obs": psnr_region(rec[k], seq[k], mask[k]) if tr else np.nan,
                           "psnr_unobs": psnr_region(rec[k], seq[k], 1 - mask[k]) if tr else np.nan,
                           "enstrophy_ratio": enstrophy(rec[k]) / enstrophy(seq[k])})
    spec = np.mean([energy_spectrum(rec[k]) for k in test], 0)
    kk = np.arange(1, len(spec) + 1)
    good = (kk <= 32) & (spec_gt > 1e-8 * spec_gt.max())                      # resolved, non-negligible shells
    res["spec_log_err"] = float(np.mean(np.abs(np.log10(np.maximum(spec[good], 1e-30) / spec_gt[good]))))
    res["enstrophy_ratio_test"] = float(np.mean([enstrophy(rec[k]) / enstrophy(seq[k]) for k in test]))
    res["transport_residual"] = float(transport_loss(rec[:-1], rec[1:], frame_dt))
    spec_rows = [{**key, "k": int(k), "E_rec": float(e), "E_gt": float(g)} for k, e, g in zip(kk, spec, spec_gt)]
    return res, frame_rows, spec_rows


def pair_batch(T, n, dev):
    """Random consecutive frame pairs (k, k+1), over all frames: also those without observations."""
    k = torch.randint(T - 1, (n,), device=dev)
    return k, k + 1


def train_grid(lam, tr, seed, si, obs, mask, train_idx, args, dev, init=None):
    """Substrate control for the flow: one free value per pixel and frame, the same data term, optimiser length and
    priors as the Gaussians (temporal smoothness of the values, self-induced transport). init: starting fields."""
    T = obs.shape[0]
    torch.manual_seed(si + 1000 * seed)
    x = (init.clone() if init is not None else
         interp_baseline(obs, mask, train_idx.tolist(), T) if args.grid_init == "interp"
         else torch.zeros_like(obs)).to(dev).requires_grad_(True)
    opt = torch.optim.Adam([{"params": [x], "lr": args.lr_grid, "base_lr": args.lr_grid}])
    m = mask[train_idx]
    for it in range(1, args.iters + 1):
        loss = (((x[train_idx] - obs[train_idx]) ** 2) * m).sum() / m.sum().clamp(min=1)
        if lam:
            loss = loss + lam * ((x[1:] - x[:-1]) ** 2).mean()
        if tr:
            loss = loss + tr * transport_loss(x[:-1], x[1:], args.frame_dt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        cosine_lr(opt, None, it, args.iters)
        if it % max(args.iters // 4, 1) == 0:
            log(f"    iter {it:5d}  loss {loss.item():.3e}")
    return x.detach()


def train_model(kind, lam, seed, si, obs, mask, train_idx, t_all, field, args, dev, tr=0.0):
    """Fit canonical Gaussians + deformation to the observed pixels of the training frames. Returns (rec, net)."""
    T = obs.shape[0]
    torch.manual_seed(si + 1000 * seed)
    net = make_net(kind, args).to(dev)
    seq_net = isinstance(net, (DeformMamba, DeformGRU, DeformFRMamba))   # includes gru_bi
    g0 = torch.Generator(device=dev).manual_seed(si + 1000 * seed)
    canon = field.init_from_field(obs[0] * mask[0], args.n_gauss, scale=2.0, generator=g0)
    canon.requires_grad_(True)
    groups = [{"params": [canon], "lr": args.lr_gauss, "base_lr": args.lr_gauss}]
    if any(True for _ in net.parameters()):
        groups.append({"params": list(net.parameters()), "lr": args.lr_net, "base_lr": args.lr_net})
    opt = torch.optim.Adam(groups)
    for it in range(1, args.iters + 1):
        bidx = train_idx[torch.randint(len(train_idx), (min(args.batch_frames, len(train_idx)),), device=dev)]
        if seq_net:     # one pass over all frames serves the data term and the smoothness term
            full = net(canon[:, :2] / 128.0, t_all, None, full=True)
            delta = full[bidx]
        else:
            delta = net(canon[:, :2] / 128.0, t_all, bidx)
        params = apply_deform(canon, delta)
        pred = torch.stack([field.render(params[b]) for b in range(len(bidx))])
        m = mask[bidx]
        loss = (((pred - obs[bidx]) ** 2) * m).sum() / m.sum().clamp(min=1)
        if lam and kind != "static":
            # smooth motion: offsets at t and t+1 should be close (also covers frames without observations)
            nxt = (bidx + 1).clamp(max=T - 1)
            delta_next = full[nxt] if seq_net else net(canon[:, :2] / 128.0, t_all, nxt)
            loss = loss + lam * ((delta_next - delta) ** 2).mean()
        if tr:
            k0, k1 = pair_batch(T, args.transport_pairs, dev)
            uniq, inv = torch.unique(torch.cat([k0, k1]), return_inverse=True)       # render each frame once
            pp = apply_deform(canon, full[uniq] if seq_net else net(canon[:, :2] / 128.0, t_all, uniq))
            w = torch.stack([field.render(pp[b]) for b in range(len(uniq))])[inv]
            loss = loss + tr * transport_loss(w[:len(k0)], w[len(k0):], args.frame_dt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        cosine_lr(opt, None, it, args.iters)
        if it % max(args.iters // 4, 1) == 0 or it == args.iters:
            log(f"    iter {it:5d}  loss {loss.item():.3e}")
    with torch.no_grad():
        allp = apply_deform(canon, net(canon[:, :2] / 128.0, t_all, torch.arange(T, device=dev)))
        rec = torch.stack([field.render(allp[k]) for k in range(T)])
    return rec, net, canon


def run_ns4d(args):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = os.path.join(args.out, "ns4d")
    os.makedirs(out, exist_ok=True)
    dev = args.device
    ensure_inversebench(args.ib_dir)
    seqs = ns_sequences(args, dev)
    T = seqs[0].shape[0]
    t_all = torch.linspace(0, 1, T, device=dev)
    test = list(range(2, T, 4))                                        # held-out (test) time steps
    val = [k for k in (args.val_frames or []) if k < T]
    assert not set(val) & set(test), "validation frames must not be test frames"
    train = [k for k in range(T) if k not in set(test) | set(val)]
    train_idx = torch.tensor(train, device=dev)
    ftype = {k: "test" if k in test else "val" if k in val else "train" for k in range(T)}
    field = GaussianField(2, (128, 128), h=args.window, nonneg=False, wrap=True, device=dev)  # periodic domain
    use_tr = any(v > 0 for v in args.transport_reg)
    combos = [(a, b) for a in args.temporal_reg for b in args.transport_reg]
    lams = {kind: [(0.0, 0.0)] if kind in NO_NET else
            [choose_lambda(args.lambda_from, kind, transport=use_tr)] if args.lambda_from else combos
            for kind in args.deform}
    seeds = [0] if args.seeds is None else args.seeds
    log(f"[ns4d] {len(seqs)} flows x {T} frames; train {train}, val {val}, test {test}; "
        f"observed pixel ratios {args.obs_ratios}; deformations {args.deform}; weights {lams}; seeds {seeds}")

    rows, frame_rows, spec_rows, examples = [], [], [], {}
    for ratio in args.obs_ratios:
        for si, seq in enumerate(seqs):
            if args.flows is not None and si not in args.flows:
                continue
            mask, obs = observe(seq, si, ratio, args, dev)
            spec_gt = np.mean([energy_spectrum(seq[k]) for k in test], 0)
            for kind in args.deform:
                lam_list = lams[kind]
                if args.lambda_per_flow and args.lambda_from and kind not in NO_NET:
                    lam_list = [choose_lambda(args.lambda_from, kind, sample=si, transport=use_tr)]
                for lam, tr in lam_list:
                    for seed in ([0] if kind.startswith("interp") else seeds):
                        log(f"[ns4d] ratio {ratio}, flow {si}, deform={kind}, lambda={lam}, "
                            f"transport={tr}, seed={seed}")
                        t0 = time.time()
                        if kind == "interp":
                            rec, net, canon = interp_baseline(obs, mask, train, T), None, None
                        elif kind == "interp_tr":
                            rec = transport_interp(interp_baseline(obs, mask, train, T), train, args.frame_dt)
                            net, canon = None, None
                        elif kind == "grid":
                            rec, net, canon = train_grid(lam, tr, seed, si, obs, mask, train_idx, args, dev), None, None
                        else:
                            rec, net, canon = train_model(kind, lam, seed, si, obs, mask, train_idx, t_all,
                                                          field, args, dev, tr=tr)
                        train_time = time.time() - t0
                        key = dict(obs_ratio=ratio, sample=si, deform=kind, temporal_reg=lam, transport_reg=tr, seed=seed,
                                   frames=T, reynolds=args.reynolds, ns_noise=args.ns_noise)
                        res, fr, sp = score(rec, seq, mask, train, val, test, ftype, spec_gt, key, args.frame_dt)
                        frame_rows += fr
                        spec_rows += sp
                        n_net = sum(p.numel() for p in net.parameters()) if net is not None else 0
                        rows.append({**key, **res, "n_gauss": canon.shape[0] if canon is not None else 0,
                                     "net_params": n_net, "time_s": round(train_time, 1)})
                        log(f"    -> PSNR test {res['heldout_frames_psnr']:.2f} dB"
                            + (f" | val {res['val_frames_psnr']:.2f}" if val else "")
                            + f" | observed px {res['train_obs_psnr']:.2f} | unobserved px "
                              f"{res['train_unobs_psnr']:.2f} | {n_net} net params ({train_time:.0f}s)")
                        if si == 0 and seed == seeds[0]:
                            examples[(ratio, kind, lam, tr)] = rec.cpu()
                            if net is not None:
                                torch.save({"canonical": canon.detach().cpu(), "net": net.state_dict()},
                                           os.path.join(out, f"model_ratio{ratio}_{kind}_lam{lam}_tr{tr}_flow0.pt"))
                        # write after every model, so a time-out keeps what is done
                        pd.DataFrame(rows).to_csv(os.path.join(out, "results.csv"), index=False)
                        pd.DataFrame(frame_rows).to_csv(os.path.join(out, "per_frame.csv"), index=False)
                        pd.DataFrame(spec_rows).to_csv(os.path.join(out, "spectra.csv"), index=False)

    df = pd.DataFrame(rows)
    cols = [c for c in df.columns if c.endswith(("rel_l2", "psnr", "ssim", "err", "test"))] + ["net_params", "time_s"]
    grp = df.groupby(["obs_ratio", "deform", "temporal_reg", "transport_reg"])
    summ = grp[cols].mean().join(grp[["heldout_frames_psnr"]].std().add_suffix("_std"))
    summ["n_runs"] = grp.size()
    summ = summ.round(4)
    summ.to_csv(os.path.join(out, "summary.csv"))
    log(f"[ns4d] summary\n{summ.to_string()}")

    # figure: flow 0, a few frames incl. test ones, for every (ratio, deform, weight)
    show = sorted(set([0, test[0], T // 2, test[-1], T - 1]))
    keys = list(examples.keys())
    fig, ax = plt.subplots(1 + len(keys), len(show), figsize=(2.2 * len(show), 2.2 * (1 + len(keys))), squeeze=False)
    for j, k in enumerate(show):
        tag = " (test)" if k in test else ""
        ax[0, j].imshow(seqs[0][k].cpu(), cmap="RdBu_r", vmin=-1, vmax=1)
        ax[0, j].set_title(f"GT t={k}{tag}", fontsize=7)
        for i, key in enumerate(keys):
            ax[i + 1, j].imshow(examples[key][k], cmap="RdBu_r", vmin=-1, vmax=1)
            ax[i + 1, j].set_title(f"{key[1]} λ={key[2]} tr={key[3]}, obs {key[0]:.0%}", fontsize=7)
    for a in ax.flat:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "reconstructions.png"), dpi=130)
    plt.close(fig)
    return summ
