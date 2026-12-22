"""Inverse scattering with Gaussians (2D and 3D): direct fit, physics fit, pixel/voxel baseline, experiment runner."""
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .gaussians import GaussianField
from .gmamba import GaussPointMamba
from .metrics import psnr, rel_l2, ssim
from .physics import Born3D, SliceScatter, add_noise
from .utils import cosine_lr, ensure_inversebench, ensure_lmdb_dataset, log, read_lmdb_images
from .volumes import load_volumes, synthetic_nuclei_volume


def saturate(s):
    """Bounded density f = 1 - exp(-s) in [0, 1): overlapping Gaussians cannot overshoot (like opacity in 3DGS)."""
    return 1.0 - torch.exp(-s)


def fit_scatter(gt, field, mode, op=None, y=None, n_init=400, n_max=4000, iters=3000, lr=0.05,
                densify_every=250, n_add=None, densify_until=0.6, l1=0.0, seed=0, log_every=500,
                bounded=False, init_field=None, gnet=None, gnet_lr=1e-3, residual_every=10, tv=0.0,
                freeze_geometry=False):
    """mode='direct': MSE to ground truth.  mode='physics': ||A f - y||^2/||y||^2 (gt only for metrics).
    bounded: the field is 1 - exp(-sum of Gaussians), so it stays in [0, 1) like the clipped grid baseline.
    init_field: start from Gaussians fitted to this field (e.g. the grid reconstruction) instead of uniform.
    gnet: optional GaussPointMamba; the rendered Gaussians are gnet(p) = p + delta(p), fitted jointly.
    tv: total-variation weight on the rendered field (the same edge prior as the TV grid baseline).
    freeze_geometry: positions, scales and rotations stay at their initial values and densification is off;
    only the amplitudes are fitted (or, with an amplitude-only gnet, only the network)."""
    g = torch.Generator(device=gt.device).manual_seed(seed)
    n_add = n_add or max(50, n_init // 4)
    if mode == "direct":
        p = field.init_from_field(gt, n_init, generator=g)
    elif init_field is not None:
        src = -torch.log1p(-init_field.clamp(0, 0.95)) if bounded else init_field
        p = field.init_from_field(src, n_init, generator=g)
    else:
        p = field.init_uniform(n_init, generator=g)
    p = p.requires_grad_(True)
    if freeze_geometry:
        densify_every = 0
        gmask = torch.zeros(1, p.shape[1], device=p.device)
        if gnet is None or not getattr(gnet, "amp_only", False):
            gmask[0, -1] = 1.0                           # free amplitudes; with an amplitude-only net: nothing free
        p.register_hook(lambda gr: gr * gmask)
    render0 = (lambda q: saturate(field.render(q))) if bounded else field.render
    resid = None
    if gnet is not None:
        gnet.update_patches(p)
        opt_net = torch.optim.Adam(gnet.parameters(), lr=gnet_lr)
        for pg in opt_net.param_groups:
            pg["base_lr"] = gnet_lr
        eff = lambda q: gnet(q, resid)                     # noqa: E731
    else:
        eff = lambda q: q                                  # noqa: E731
    render = lambda q: render0(eff(q))                     # noqa: E731
    opt = torch.optim.Adam([p], lr=lr)
    ynorm = (y.abs() ** 2).sum() if y is not None else None
    t0 = time.time()
    for it in range(1, iters + 1):
        img = render(p)
        r_meas = None if mode == "direct" else op(img) - y
        loss = F.mse_loss(img, gt) if mode == "direct" else (r_meas.abs() ** 2).sum() / ynorm
        if gnet is not None and gnet.residual_feat and mode != "direct" and (it == 1 or it % residual_every == 0):
            with torch.no_grad():                  # what the measurements still ask for, as a token feature
                r = op.adjoint_real(-r_meas.detach()).view(gt.shape)
                resid = r / r.abs().max().clamp(min=1e-12)
        if l1 and mode != "direct":
            loss = loss + l1 * img.mean()          # sparsity: no mass where the measurements don't ask for it
        if tv and mode != "direct":
            loss = loss + tv * total_variation(img)   # same edge prior as the TV grid, on the rendered field
        opt.zero_grad()
        if gnet is not None:
            opt_net.zero_grad()
        loss.backward()
        opt.step()
        cosine_lr(opt, lr, it, iters)
        if gnet is not None:
            opt_net.step()
            cosine_lr(opt_net, gnet_lr, it, iters)
        if densify_every and it % densify_every == 0 and it <= densify_until * iters:
            with torch.no_grad():
                img = render(p)
                if mode == "direct":
                    res = gt - img
                else:
                    res = op.adjoint_real(y - op(img)).view(gt.shape)
                    res = res / res.abs().max().clamp(min=1e-12) * 0.3
                keep = field.amplitude(eff(p)) > 1e-3
                k = max(0, min(n_add, n_max - int(keep.sum())))
                new = []
                if k:
                    idx = torch.topk(res.abs().flatten(), k).indices
                    mu = torch.stack(torch.unravel_index(idx, field.grid), -1).float()
                    new = [field.make(mu, 1.5, res.flatten()[idx].abs().clamp(min=0.02))]
                p = torch.cat([p.detach()[keep]] + new, 0).requires_grad_(True)
                cur = opt.param_groups[0]["lr"]
                opt = torch.optim.Adam([p], lr=cur)
                opt.param_groups[0]["base_lr"] = lr
                if gnet is not None:
                    gnet.update_patches(p)
        if it % log_every == 0 or it == iters:
            with torch.no_grad():
                log(f"    iter {it:5d}  loss {loss.item():.3e}  PSNR {psnr(render(p).clamp(0, 1), gt):6.2f} dB  #G {p.shape[0]}")
    with torch.no_grad():
        rec = render(p).clamp(0, 1)
        if gnet is not None:
            p = eff(p)
    return p.detach(), rec, {"psnr": psnr(rec, gt), "ssim": ssim(rec, gt), "rel_l2": rel_l2(rec, gt),
                             "n_gauss": p.shape[0], "time_s": round(time.time() - t0, 1)}


def total_variation(x):
    """Anisotropic total variation: mean absolute difference between neighbouring pixels/voxels, per axis."""
    return sum((x.diff(dim=d).abs().mean()) for d in range(x.ndim))


def fit_grid_baseline(gt, op, y, iters=3000, lr=0.01, l1=0.0, tv=0.0, down=1):
    """Baseline: optimise every pixel/voxel directly with the same physics loss (and optionally the same
    sparsity term and a total-variation term), projected to 0 <= f <= 1.
    down > 1: the unknowns live on a grid `down` times coarser per axis and are linearly upsampled to the
    full grid (fewer degrees of freedom, for a DOF curve); sparsity and TV act on the upsampled field."""
    shape = tuple(-(-s // down) for s in gt.shape)
    x = torch.zeros(shape, device=gt.device, requires_grad=True)
    mode = "trilinear" if gt.ndim == 3 else "bilinear"
    up = (lambda v: v) if down == 1 else \
        (lambda v: F.interpolate(v[None, None], size=gt.shape, mode=mode, align_corners=False)[0, 0])
    opt = torch.optim.Adam([x], lr=lr)
    ynorm = (y.abs() ** 2).sum()
    t0 = time.time()
    for _ in range(iters):
        f = up(x)
        loss = ((op(f) - y).abs() ** 2).sum() / ynorm
        if l1:
            loss = loss + l1 * f.mean()
        if tv:
            loss = loss + tv * total_variation(f)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(0, 1)
    with torch.no_grad():
        rec = up(x).clamp(0, 1)
    return rec, {"psnr": psnr(rec, gt), "ssim": ssim(rec, gt), "rel_l2": rel_l2(rec, gt),
                 "n_gauss": 0, "n_params": x.numel(), "time_s": round(time.time() - t0, 1)}


def choose_tv(path):
    """TV weight with the best mean PSNR on the tuning volumes (separate from the test volumes)."""
    import pandas as pd
    df = pd.read_csv(path)
    df = df[df["method"].astype(str).str.startswith("grid_tv")]
    by = df.groupby("tv")["psnr"].mean()
    tv = float(by.idxmax())
    log(f"[scatter] TV weight from {path}: PSNR by weight {by.round(3).to_dict()} -> chose {tv}")
    return tv


ARMS = ["grid", "grid_tv", "gaussians", "gaussians_tv"]
# the other two cells of the prior factorial {none, l1} x {none, TV}: no prior at all, and TV without sparsity
EXTRA_ARMS = ["grid_none", "grid_tvonly", "gaussians_none", "gaussians_tvonly"]


def choose_arms(path):
    """From a tuning results.csv (rows with method grid/gaussians and columns l1, tv), the (l1, tv) with the
    best mean PSNR on the tuning volumes for each arm: grid and Gaussians, each with sparsity only (tv = 0),
    with sparsity + TV, with TV only (l1 = 0) and with no prior (l1 = tv = 0). An arm without tuning rows is left
    out. The sparsity + TV arm must use both (l1 > 0). Full-resolution grid only."""
    import pandas as pd
    df = pd.read_csv(path)
    if "down" in df:
        df = df[(df["method"] != "grid") | (df["down"].fillna(1) == 1)]
    out = {}
    for kind in ("grid", "gaussians"):
        d = df[df["method"] == kind]
        for arm, sel in ((kind, (d["tv"] == 0) & (d["l1"] > 0)), (kind + "_tv", (d["tv"] > 0) & (d["l1"] > 0)),
                         (kind + "_none", (d["tv"] == 0) & (d["l1"] == 0)),
                         (kind + "_tvonly", (d["tv"] > 0) & (d["l1"] == 0))):
            by = d[sel].groupby(["l1", "tv"])["psnr"].mean()
            if by.empty:
                continue
            l1, tv = by.idxmax()
            out[arm] = (float(l1), float(tv))
            log(f"[scatter] {arm}: tuning PSNR by (l1, tv) {by.round(3).to_dict()} -> chose l1={l1:g}, tv={tv:g}")
            edge = [float(v) for v, grid in ((l1, sorted(d[sel].l1.unique())), (tv, sorted(d[sel].tv.unique())))
                    if len(grid) > 1 and v in (grid[0], grid[-1])]
            if edge:
                log(f"[scatter] WARNING {arm}: chosen value(s) {edge} on the edge of the tuning range")
    return out


def n_schedule(n_final, iters, densify_every=250, densify_until=0.6):
    """Initial count and per-step additions so that densification ends at (at most) n_final Gaussians."""
    steps = max(1, int(densify_until * iters) // densify_every)
    n_init = max(1, round(n_final * 4 / 11))
    n_add = max(1, -(-(n_final - n_init) // steps))
    return n_init, n_add, n_final


def run_arms_volume(args, gt, op, y, field, meta, dim, cfg, seeds, n_init, n_max, n_add, examples, out, i0):
    """One volume under the tuned four-arm protocol. cfg: arm -> list of (l1, tv). Gaussians are initialised
    from the sparsity-only grid with the same l1 as the Gaussian arm (as in the earlier runs), so the arms
    differ only in the prior that is added on top."""
    rows, grids = [], {}

    def grid(l1, tv, down=1):
        key = (l1, tv, down)
        if key not in grids:
            grids[key] = fit_grid_baseline(gt, op, y, iters=args.iters, l1=l1, tv=tv, down=down)
        return grids[key]

    for arm in ("grid", "grid_tv", "grid_none", "grid_tvonly"):
        for l1, tv in cfg.get(arm, []):
            for down in args.grid_down:
                rec, r = grid(l1, tv, down)
                rows.append({**meta, "seed": 0, "method": arm if args.tuned_from else "grid", "l1": l1, "tv": tv,
                             "down": down, **r})
                log(f"    {arm} l1={l1:g} tv={tv:g} down={down}: {r['psnr']:.2f} dB ({r['n_params']} params)")
    for arm in ("gaussians", "gaussians_tv", "gaussians_none", "gaussians_tvonly"):
        for l1, tv in cfg.get(arm, []):
            init = grid(l1, 0.0)
            for seed in seeds:
                fs = meta["sample"] + 1000 * seed
                gnet = None
                if args.gmamba != "none":
                    torch.manual_seed(fs)
                    gnet = GaussPointMamba(dim, field.P, field.grid, mode=args.gmamba,
                                           residual_feat=args.gm_residual, amp_only=args.gm_amp_only,
                                           d_model=args.gm_d_model).to(gt.device)
                p, rec, r = fit_scatter(gt, field, "physics", op=op, y=y, n_init=n_init, n_max=n_max, n_add=n_add,
                                        iters=args.iters, seed=fs, log_every=max(args.iters // 4, 1),
                                        bounded=args.bounded, init_field=init[0], gnet=gnet, l1=l1, tv=tv,
                                        densify_until=args.densify_until, freeze_geometry=args.freeze_geometry)
                r["n_params"] = r["n_gauss"] * field.P
                r["net_params"] = gnet.n_params() if gnet is not None else 0
                r["time_s"] = round(r["time_s"] + init[1]["time_s"], 1)
                rows.append({**meta, "seed": seed, "method": arm if args.tuned_from else "gaussians",
                             "l1": l1, "tv": tv, "down": 1, "n_final": args.n_final, **r})
                log(f"    {arm} l1={l1:g} tv={tv:g} seed {seed}: {r['psnr']:.2f} dB, {r['n_gauss']} Gaussians")
                if i0 == 0 and seed == seeds[0]:
                    examples[(arm, l1, tv)] = rec.cpu()
    return rows


def run_scatter(args, dim):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    task = f"scatter{dim}d"
    out = os.path.join(args.out, task)
    os.makedirs(out, exist_ok=True)
    dev = args.device
    ensure_inversebench(args.ib_dir)

    # ---- data
    if dim == 2:
        folder = ensure_lmdb_dataset("inv-scatter-test", args.data_dir, args.local_dir)
        gts = [torch.from_numpy(im).to(dev) for im in read_lmdb_images(folder, args.vol_start + args.samples)][args.vol_start:]
        field = GaussianField(2, (128, 128), h=args.window, nonneg=True, device=dev, beta=args.gauss_beta)
        source = "InverseBench inv-scatter-test"
    else:
        if args.volumes:
            gts = load_volumes(args.volumes, args.vol_start + args.samples, args.depth, dev,
                               crop=args.crop, blur_sigma=args.blur_sigma)[args.vol_start:]
            source = (f"smooth (blur sigma {args.blur_sigma:g} voxels) " if args.blur_sigma else "") + f"BBBC024 volumes {args.vol_start}..{args.vol_start + len(gts) - 1} from {args.volumes}"
        else:
            gts = [torch.from_numpy(synthetic_nuclei_volume(args.depth, 128, 128, seed=100 + i)).to(dev)
                   for i in range(args.vol_start, args.vol_start + args.samples)]
            source = "synthetic HL60-like nuclei (no --volumes given)"
        field = GaussianField(3, (args.depth, 128, 128), h=args.window, nonneg=True, device=dev, beta=args.gauss_beta)
    born = dim == 3 and args.physics == "born3d"
    if born and args.noise_rel is None:
        args.noise_rel = 0.02          # ~ the SNR of the InverseBench 2D setting (sigma 1e-4 vs rms(y) ~ 5e-3)
    log(f"[{task}] {len(gts)} samples, shape {tuple(gts[0].shape)}, source: {source}, "
        f"physics: {'true 3D Born, %d transmitters' % args.transmitters if born else 'InverseBench 2D operator' + (' per slice' if dim == 3 else '')}, "
        f"kernel beta={args.gauss_beta}, bounded={args.bounded}, PointMamba={args.gmamba}")

    n_init = args.n_init or args.n_gauss // (8 if dim == 2 else 4)
    arm_mode = bool(args.tune_l1 or args.tuned_from)
    n_add_arm, n_max_arm = args.densify_add, args.n_gauss
    if args.n_final:
        n_init, n_add_arm, n_max_arm = n_schedule(args.n_final, args.iters, densify_until=args.densify_until)
        log(f"[{task}] n_final {args.n_final}: start with {n_init}, add {n_add_arm} per densification step")
    if args.freeze_geometry and args.n_final:
        n_init = n_max_arm = args.n_final                  # fixed geometry: all Gaussians from the start
    arm_cfg = {}
    if args.tuned_from:
        chosen = choose_arms(args.tuned_from)
        arm_cfg = {a: [chosen[a]] for a in (args.arms or ARMS) if a in chosen}
        missing = [a for a in (args.arms or ARMS) if a not in chosen]
        if missing:
            raise ValueError(f"arms {missing} have no tuning rows in {args.tuned_from}")
    elif args.tune_l1:
        combos = [(l1, tv) for l1 in args.tune_l1 for tv in (args.tune_tv or [0.0])]
        arm_cfg = {"grid": combos}
        if not args.skip_gauss:
            arm_cfg["gaussians"] = [(l1, tv) for l1 in args.tune_l1 for tv in (args.tune_tv_gauss or args.tune_tv or [0.0])]
    if arm_mode:
        log(f"[{task}] arms: {arm_cfg}")
    dens = dict(n_add=args.densify_add, densify_until=args.densify_until, l1=args.l1)
    rows, examples = [], {}

    # ---- A: direct fit (representation check)
    if not args.skip_direct:
        for i, gt in enumerate(gts):
            log(f"[{task}] A direct fit, sample {i}")
            p, rec, r = fit_scatter(gt, field, "direct", n_init=n_init, n_max=args.n_gauss, iters=args.iters,
                                    seed=i, log_every=max(args.iters // 4, 1))
            rows.append({"experiment": "A_direct", "receivers": None, "sample": i, "method": "gaussians", **r})
            if i == 0:
                examples["direct"] = rec.cpu()
                torch.save(p.cpu(), os.path.join(out, "A_direct_sample0_params.pt"))

    # ---- B: reconstruction from measurements
    for R in args.receivers:
        if born:
            op = Born3D(tuple(gts[0].shape), R, dev, transmitters=args.transmitters)
            log(f"[{task}] B physics, {R} receivers, {op.n_meas} measurements for {gts[0].numel()} voxels "
                f"(adjoint check: {op.check(gts[0]):.1e})")
        else:
            op = SliceScatter(R, dev)
            log(f"[{task}] B physics, {R} receivers (operator check vs InverseBench: {op.check(gts[0].view(-1, 128, 128)[gts[0].view(-1, 128 * 128).sum(1).argmax()]):.1e})")
        tvs = [choose_tv(args.grid_tv_from)] if args.grid_tv_from else (args.grid_tv or [])
        seeds = args.seeds or [0]
        for i0, gt in enumerate(gts):
            i = i0 + args.vol_start                       # global volume index: same noise everywhere
            gen = torch.Generator(device=dev).manual_seed(1000 + i)
            y0 = op(gt)
            sigma = args.noise_rel * y0.abs().pow(2).mean().sqrt().item() if args.noise_rel else args.noise
            y = add_noise(y0, sigma, gen)
            snr = 20 * np.log10(y0.abs().pow(2).mean().sqrt().item() / max(sigma, 1e-30))
            meta = {"experiment": "B_physics", "receivers": R, "sample": i, "snr_db": round(snr, 1),
                    "noise_rel": args.noise_rel, "blur_sigma": args.blur_sigma}
            if arm_mode:
                log(f"[{task}]   volume {i}")
                rows += run_arms_volume(args, gt, op, y, field, meta, dim, arm_cfg, args.seeds or [0],
                                        n_init, n_max_arm, n_add_arm, examples, out, i0)
                pd.DataFrame(rows).to_csv(os.path.join(out, "results.csv"), index=False)
                continue
            # grids are deterministic: once per volume
            grid_done, rec_b, rb = None, None, None
            if args.init_from_grid or not args.skip_grid:
                log(f"[{task}]   volume {i}: grid (sparsity {args.grid_l1})")
                grid_done = fit_grid_baseline(gt, op, y, iters=args.iters, l1=args.grid_l1)
                rec_b, rb = grid_done
                if not args.skip_grid:
                    rows.append({**meta, "seed": 0, "method": "grid_baseline", "n_params": gt.numel(), **rb})
                    log(f"[{task}]   -> grid {rb['psnr']:.2f} dB / SSIM {rb['ssim']:.3f}")
            for tv in tvs:
                rec_t, rt = fit_grid_baseline(gt, op, y, iters=args.iters, l1=args.grid_l1, tv=tv)
                rows.append({**meta, "seed": 0, "method": f"grid_tv{tv:g}", "tv": tv, "n_params": gt.numel(), **rt})
                log(f"[{task}]   -> grid + TV {tv:g}: {rt['psnr']:.2f} dB / SSIM {rt['ssim']:.3f}")
            if args.skip_gauss:
                continue
            for seed in seeds:
                fs = i + 1000 * seed                      # fit seed (seed 0 = the earlier runs)
                log(f"[{task}]   volume {i}, seed {seed}: Gaussians")
                gnet = None
                if args.gmamba != "none":
                    torch.manual_seed(fs)
                    gnet = GaussPointMamba(dim, field.P, field.grid, mode=args.gmamba,
                                           residual_feat=args.gm_residual).to(dev)
                p, rec_g, rg = fit_scatter(gt, field, "physics", op=op, y=y, n_init=n_init, n_max=args.n_gauss,
                                           iters=args.iters, seed=fs, log_every=max(args.iters // 4, 1),
                                           bounded=args.bounded,
                                           init_field=grid_done[0] if args.init_from_grid else None,
                                           gnet=gnet, **dens)
                rg["n_params"] = rg["n_gauss"] * field.P
                rg["net_params"] = gnet.n_params() if gnet is not None else 0
                if args.init_from_grid:
                    rg["time_s"] = round(rg["time_s"] + grid_done[1]["time_s"], 1)   # include the initialising grid
                rows.append({**meta, "seed": seed, "method": "gaussians", **rg})
                log(f"[{task}]   -> Gaussians {rg['psnr']:.2f} dB / SSIM {rg['ssim']:.3f}"
                    + (f"   grid {rb['psnr']:.2f} dB" if rb else ""))
                if i0 == 0 and seed == seeds[0]:
                    examples[R] = (rec_g.cpu(), None if rec_b is None else rec_b.cpu(), rg, rb)
                    torch.save(p.cpu(), os.path.join(out, f"B_physics_R{R}_sample{i}_params.pt"))
            pd.DataFrame(rows).to_csv(os.path.join(out, "results.csv"), index=False)   # survive a time-out

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "results.csv"), index=False)
    cols = [c for c in ["psnr", "ssim", "rel_l2", "n_gauss", "n_params", "net_params", "time_s"] if c in df]
    keys = ["experiment", "receivers", "method"] + [c for c in ("l1", "tv", "down", "n_final") if arm_mode and c in df]
    grp = df.groupby(keys, dropna=False)
    summ = grp[cols].mean()
    std = grp[["psnr", "ssim"]].std().add_suffix("_std")      # spread over samples
    summ = summ.join(std)
    summ["n_samples"] = grp.size()
    summ = summ.round(3)
    summ.to_csv(os.path.join(out, "summary.csv"))
    log(f"[{task}] summary\n{summ.to_string()}")

    if not examples:                                      # grids only: no figure
        return summ
    if arm_mode:                                          # one panel per Gaussian arm, first volume
        def sl(v):
            return v[v.shape[0] // 2] if v.ndim == 3 else v
        items = [("ground truth", gts[0].cpu())] + [(f"{a} l1={l1:g} tv={tv:g}", r) for (a, l1, tv), r in examples.items()]
        items = items[:8]
        fig, ax = plt.subplots(1, len(items), figsize=(2.6 * len(items), 3))
        for a, (t, im) in zip(np.atleast_1d(ax), items):
            a.imshow(sl(im).numpy(), cmap="gray", vmin=0, vmax=1)
            a.set_title(t, fontsize=7)
            a.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "reconstructions.png"), dpi=130)
        plt.close(fig)
        return summ
    # ---- figure: first volume (middle slice for 3D)
    def sl(v):
        return v[v.shape[0] // 2] if v.ndim == 3 else v
    cols = [("ground truth", sl(gts[0].cpu()))]
    if "direct" in examples:
        cols.append(("direct fit", sl(examples["direct"])))
    for R in args.receivers:
        g, b, rg, rb = examples[R]
        cols.append((f"Gaussians {R} rec.\n{rg['psnr']:.1f} dB", sl(g)))
        if b is not None:
            cols.append((f"grid {R} rec.\n{rb['psnr']:.1f} dB", sl(b)))
    fig, ax = plt.subplots(1, len(cols), figsize=(2.6 * len(cols), 3))
    for a, (t, im) in zip(np.atleast_1d(ax), cols):
        a.imshow(im.numpy(), cmap="gray", vmin=0, vmax=1)
        a.set_title(t, fontsize=8)
        a.axis("off")
    fig.suptitle(f"{task}: sample 0" + (" (middle slice)" if dim == 3 else "")
                 + (", true 3D Born physics" if born else "") + (f", kernel beta={args.gauss_beta:g}" if args.gauss_beta != 1 else "")
                 + (f", PointMamba ({args.gmamba})" if args.gmamba != "none" else ""))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "reconstructions.png"), dpi=130)
    plt.close(fig)
    return summ
