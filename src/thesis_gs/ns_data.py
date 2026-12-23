"""Navier-Stokes vorticity sequences rolled out with the InverseBench solver."""
import math
import os
import time

import torch

from .utils import ensure_lmdb_dataset, log, read_lmdb_images


def ns_sequences(args, dev):
    """Initial vorticity from InverseBench NS test set, rolled out with InverseBench's solver.
    Returns list of tensors (T, 128, 128), normalised by 10 (vorticity range is about +-10)."""
    cache = os.path.join(args.out, "ns4d", f"sequences_n{args.samples}_T{args.frames}_dt{args.frame_dt}"
                         + ("" if args.reynolds == 200 else f"_Re{args.reynolds:g}") + ".pt")
    if os.path.exists(cache):
        log(f"[ns4d] loading cached sequences {cache}")
        return [s.to(dev) for s in torch.load(cache)]
    from inverse_problems.navier_stokes import NavierStokes2d
    folder = ensure_lmdb_dataset("navier-stokes-test", args.data_dir, args.local_dir)
    w0s = read_lmdb_images(folder, args.samples)
    solver = NavierStokes2d(128, 128, 2 * math.pi, 2 * math.pi, device=dev, dtype=torch.float64)
    t = torch.linspace(0, 2 * math.pi, 129, device=dev, dtype=torch.float64)[:-1]
    _, yy = torch.meshgrid(t, t, indexing="ij")
    force = -4 * torch.cos(4.0 * yy)
    seqs = []
    for i, w0 in enumerate(w0s):
        t0 = time.time()
        w = torch.from_numpy(w0).to(dev, torch.float64)[None]
        frames = [w[0].float()]
        for _ in range(args.frames - 1):
            w = solver.solve(w, force, args.frame_dt, float(args.reynolds), adaptive=True)
            frames.append(w[0].float())
        seqs.append(torch.stack(frames) / 10.0)
        log(f"[ns4d] rolled out sample {i}: {args.frames} frames x dt={args.frame_dt} in {time.time() - t0:.1f}s")
    torch.save([s.cpu() for s in seqs], cache)
    return seqs


@torch.no_grad()
def ns_training_flows(args, dev, batch=16):
    """Flows for the neural operator, started from InverseBench's Navier-Stokes TRAINING set (never the test set).
    Returns (N, T, 128, 128) in half precision on the CPU, normalised by 10; the last args.op_heldout flows are kept
    out of training. Cached in data_dir in chunks, so an interrupted roll-out continues and later runs reuse it."""
    from inverse_problems.navier_stokes import NavierStokes2d
    n = args.op_flows + args.op_heldout
    cache = os.path.join(args.data_dir, f"ns_train_T{args.frames}_dt{args.frame_dt}")
    os.makedirs(cache, exist_ok=True)
    lock = open(os.path.join(cache, "lock"), "w")             # a second run waits here and then reads the cache
    try:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX)
    except ImportError:
        pass
    solver, force, out, w0s, t0 = None, None, [], None, time.time()
    for i in range(0, n, batch):
        path = os.path.join(cache, f"{i:05d}_{batch}.pt")
        if os.path.exists(path):
            out.append(torch.load(path))
            continue
        if solver is None:
            w0s = read_lmdb_images(ensure_lmdb_dataset("navier-stokes-train", args.data_dir, args.local_dir),
                                   -(-n // batch) * batch)
            assert len(w0s) >= n, f"only {len(w0s)} training fields, {n} needed"
            solver = NavierStokes2d(128, 128, 2 * math.pi, 2 * math.pi, device=dev, dtype=torch.float64)
            t = torch.linspace(0, 2 * math.pi, 129, device=dev, dtype=torch.float64)[:-1]
            force = -4 * torch.cos(4.0 * torch.meshgrid(t, t, indexing="ij")[1])
        w = torch.stack([torch.from_numpy(x) for x in w0s[i:i + batch]]).to(dev, torch.float64)
        frames = [w]
        for _ in range(args.frames - 1):
            w = solver.solve(w, force, args.frame_dt, 200.0, adaptive=True)
            frames.append(w)
        x = (torch.stack(frames, 1) / 10.0).half().cpu()
        tmp = f"{path}.{os.getpid()}"                         # two runs may write the same chunk: rename is atomic
        torch.save(x, tmp)
        os.replace(tmp, path)
        out.append(x)
        if i // batch % 10 == 0:
            log(f"[ns_operator] rolled out {i + len(x)} of {n} training flows ({time.time() - t0:.0f}s)")
    lock.close()
    return torch.cat(out)[:n]
