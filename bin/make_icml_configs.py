#!/usr/bin/env python3
"""Write the experiment configs for the ICML paper (both reviews, Dec 21 2026) as Kaggle-sized sessions.

    python bin/make_icml_configs.py            # writes configs/icml2_*.json and prints the session plan

Sessions are in priority order and are planned for "GPU T4 x2" (two runs side by side; Kaggle counts session
hours, not GPUs). Estimates come from the November T4 runs: 3D Gaussian fit ~9.7 min at 5.5k Gaussians, grid fit
~1.1 min; flow MLP 3.1, GRU 3.8 min. Not yet measured on a GPU: runs with the transport prior (assumed +5 min) and
Mamba / FR-Mamba after the scan fix (assumed 18 min; it was 37 before).

Protocol (fixed before running; see docs/icml_revision/plan.md):
- 3D: every arm is tuned on BBBC024 volumes 0-1 per noise level over l1 x TV, tested on volumes 2-11 (10 volumes),
  60 receivers, seed 0. The prior is a full factorial on both substrates: none, l1 only, TV only, l1 + TV.
  The Gaussians are tuned at the reference size (n_final 5500) and that choice is reused across the size sweep.
- Flow: all 10 flows of the InverseBench Navier-Stokes test set. Two priors on every model: temporal smoothness of
  the offsets, or self-induced transport of the rendered vorticity. Each weight is chosen per flow on that flow's own
  validation frames 8 and 16; final runs train on those frames too and are scored on test frames 2, 6, 10, 14, 18.
"""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SNR = {"s34": "0.02", "s20": "0.1"}                 # noise std relative to rms(y): 34 dB and 20 dB
GRID_TV = ["0", "0.01", "0.03", "0.1", "0.3", "1", "3"]
GAUSS_TV = {"s34": ["0", "0.03", "0.1", "0.3"], "s20": ["0", "0.3", "1", "3"]}   # bracket the grid's optimum
GAUSS_TV_SMOOTH = {"s34": ["0", "0.01", "0.03", "0.1"], "s20": ["0", "0.1", "0.3", "1"]}
L1 = ["0", "0.1", "0.3", "1"]                      # 0 = the TV-only and no-prior arms
REF = 5500


def base3d(snr, blur=None):
    a = ["--task", "scatter3d", "--physics", "born3d", "--skip_direct", "--volumes", "VOLUMES", "--crop", "0.5",
         "--receivers", "60", "--noise_rel", SNR[snr], "--bounded", "--init_from_grid"]
    return a + (["--blur_sigma", blur] if blur else [])


def fit_min(n):                                   # one Gaussian fit (3000 iterations), minutes
    return (70 + 500 * n / 5400) / 60


def tune(snr, tag="", blur=None, gtv=GAUSS_TV, l1=None):
    l1 = l1 or L1
    est = 2 * len(l1) * len(gtv[snr]) * fit_min(REF) + 2 * len(l1) * len(GRID_TV) * 1.1
    return {"name": f"tune{tag}_{snr}", "est_min": round(est),
            "args": base3d(snr, blur) + ["--samples", "2", "--tune_l1", *l1, "--tune_tv", *GRID_TV,
                                         "--tune_tv_gauss", *gtv[snr], "--n_final", str(REF)]}


def test(snr, name, arms, n=REF, start=2, count=10, extra=(), tag="", blur=None, down=("1",)):
    g = sum(a.startswith("grid") for a in arms) * len(down)
    k = sum(a.startswith("gauss") for a in arms)
    est = count * (1.1 + g * 1.1 + k * (fit_min(n) + (1.5 if "--gmamba" in extra else 0)))
    return {"name": name, "est_min": round(est),
            "args": base3d(snr, blur) + ["--samples", str(count), "--vol_start", str(start),
                                         "--tuned_from", f"TUNED/tune{tag}_{snr}/scatter3d/results.csv",
                                         "--arms", *arms, "--n_final", str(n), "--grid_down", *down, *list(extra)]}


ARMS8 = ["grid_none", "grid", "grid_tvonly", "grid_tv", "gaussians_none", "gaussians", "gaussians_tvonly", "gaussians_tv"]
ARMS4 = ["grid", "grid_tv", "gaussians", "gaussians_tv"]
MIN = {"mlp": (3.1, 8.8), "gru": (3.8, 9.5), "gru_bi": (5, 10), "mamba": (18, 23), "fr_mamba": (18, 23), "grid": (0.5, 3)}
SMOOTH = {"grid": ["0", "0.001", "0.01", "0.1"], "mamba": ["0.3", "1"], "fr_mamba": ["0.3", "1"]}     # default below
TRANSPORT = {"mamba": ["0.3", "1"], "fr_mamba": ["0.3", "1"]}      # Dec 23: 0.1 replaced by 0.3, after icml2_02 and 02b
# Added Dec 22: in icml2_02 the validation PSNR of GRU and MLP still rose at 1, the largest weight.
WIDE = ["3", "10"]
WIDE_KINDS = ("gru", "mlp", "grid")


def flow_args(kind):
    return ["--task", "ns4d", "--obs_ratios", "0.1", "--samples", "10", "--deform", kind, "--mlp_width", "175",
            "--gru_hidden", "103", "--gru_bi_hidden", "73"]


def flow_tune(kind, prior):
    tr = prior == "transport"
    w = TRANSPORT.get(kind, ["0.03", "0.1", "0.3", "1"]) if tr else SMOOTH.get(kind, ["0", "0.3", "1", "3"])
    return {"name": f"tune_{kind}_{prior}", "est_min": round(10 * len(w) * MIN[kind][tr]),
            "args": flow_args(kind) + ["--val_frames", "8", "16", "--seeds", "0"]
            + (["--temporal_reg", "0", "--transport_reg", *w] if tr else ["--temporal_reg", *w])}


def flow_tune_wide(kind):
    """The two larger transport weights; the finals read this file together with tune_<kind>_transport."""
    r = flow_tune(kind, "transport")
    a = r["args"][:r["args"].index("--transport_reg") + 1] + WIDE
    return {"name": f"tune_{kind}_transport_wide", "est_min": round(10 * len(WIDE) * MIN[kind][1]), "args": a}


def flow_final(kind, prior, seeds=3):
    tr = prior == "transport"
    files = [f"TUNED/tune_{kind}_{prior}/ns4d/results.csv"]
    if tr and kind in WIDE_KINDS:
        files.append(f"TUNED/tune_{kind}_transport_wide/ns4d/results.csv")
    return {"name": f"final_{kind}_{prior}", "est_min": round(10 * seeds * MIN[kind][tr]),
            "args": flow_args(kind) + ["--seeds", *map(str, range(seeds)), "--lambda_per_flow", "--lambda_from",
                                       *files]
            # any positive value selects the transport arm; the weight itself comes from the tuning file
            + (["--transport_reg", "1"] if tr else [])}


PRIORS = ("smooth", "transport")
FROZEN = (("free", []), ("pointmamba", ["--gmamba", "pointmamba", "--gm_amp_only"]),
          ("mlp", ["--gmamba", "mlp", "--gm_amp_only"]),
          # 1.5k parameters < 5500 amplitudes: the only arm that restricts the reachable set by counting
          ("mlp16", ["--gmamba", "mlp", "--gm_amp_only", "--gm_d_model", "16"]))
T1 = "Needs the output of icml2_01."


def check(kind, prior, w):
    """Two flows, one weight, scored on validation frames too: a first look and a timing."""
    tr = prior == "transport"
    a = flow_args(kind)
    a[a.index("--samples") + 1] = "2"
    return {"name": f"check_{kind}_{prior}", "est_min": round(2 * MIN[kind][tr]),
            "args": a + ["--val_frames", "8", "16", "--seeds", "0"]
            + (["--temporal_reg", "0", "--transport_reg", w] if tr else ["--temporal_reg", w])}


SESSIONS = [
    ("icml2_00_check", "First look on 2 flows and T4 timings: does transport help the Gaussians as it helps the grid? "
                       "Send this result before starting the long sessions.",
     [check("mamba", "smooth", "1"), check("fr_mamba", "transport", "0.3"), check("gru", "transport", "0.3"),
      check("gru", "smooth", "0.3"), check("mlp", "transport", "0.3"), check("mlp", "smooth", "0.3"),
      check("grid", "transport", "0.3"),
      {"name": "check_interp", "est_min": 1, "args": flow_args("interp")},
      {"name": "check_interp_tr", "est_min": 1, "args": flow_args("interp_tr")}]),
    ("icml2_01_tune3d", "3D: tune the prior factorial (none / l1 / TV / l1+TV) on both substrates, both noise levels.",
     [tune("s34"), tune("s20")]),
    ("icml2_02_flow_tune", "Flow, all 10 flows: per-flow weights for smoothness and for transport; MLP, GRU, grid.",
     [flow_tune("gru", "transport"), flow_tune("mlp", "transport"), flow_tune("gru_bi", "smooth"),
      flow_tune("gru", "smooth"), flow_tune("mlp", "smooth"), flow_tune("grid", "transport"),
      flow_tune("grid", "smooth"),
      {"name": "baseline_interp", "est_min": 3, "args": flow_args("interp")},
      {"name": "baseline_interp_tr", "est_min": 3, "args": flow_args("interp_tr")}]),
    ("icml2_02b_transport_wide", "Flow, all 10 flows: transport weights 3 and 10 for GRU, MLP and grid.",
     [flow_tune_wide(k) for k in WIDE_KINDS]),
    ("icml2_03_flow_final", "Flow finals, 3 seeds. Needs the outputs of icml2_02 and icml2_02b.",
     [flow_final(k, p) for k in ("gru", "mlp") for p in PRIORS[::-1]] + [flow_final("gru_bi", "smooth")]
     + [flow_final("grid", p, 1) for p in PRIORS]),
    ("icml2_04_ref3d", "3D: all eight arms on the ten test volumes at 5500 Gaussians, both noise levels. " + T1,
     [test(s, f"ref_{s}", ARMS8) for s in SNR]),
    ("icml2_05_frmamba_tune", "Flow: FR-Mamba-style deformation, per-flow weights for both priors.",
     [flow_tune("fr_mamba", p) for p in PRIORS[::-1]]),
    ("icml2_06_sweep_small", "3D size curve: 1500 / 3000 Gaussians and coarse grids. " + T1,
     [test(s, f"n{n}_{s}", ["gaussians", "gaussians_tv"], n=n) for n in (3000, 1500) for s in SNR]
     + [test(s, f"griddof_{s}", ["grid", "grid_tv"], down=("2", "3", "4")) for s in SNR]),
    ("icml2_07_sweep_13455", "3D size curve: 13455 Gaussians (5500 + the PointMamba's 88k parameters / 11), the "
                             "plain-Gaussian control. " + T1,
     [test(s, f"n13455_{s}_{st}", ["gaussians", "gaussians_tv"], n=13455, count=5, start=st)
      for st in (2, 7) for s in SNR]),
    ("icml2_08_mamba_tune", "Flow: Mamba, per-flow weights for both priors.",
     [flow_tune("mamba", p) for p in PRIORS[::-1]]),
    ("icml2_09_mamba_final", "Flow finals for Mamba and FR-Mamba, 1 seed x 10 flows. Needs icml2_05 and icml2_08.",
     [flow_final(k, p, 1) for p in PRIORS[::-1] for k in ("fr_mamba", "mamba")]),
    ("icml2_10_smooth", "3D smooth objects (masks blurred, sigma 2 voxels): tuning and four arms, both noise levels.",
     [tune(s, "_smooth", "2", GAUSS_TV_SMOOTH, L1[1:]) for s in SNR]
     + [test(s, f"smooth_ref_{s}", ARMS4, tag="_smooth", blur="2") for s in SNR]),
    ("icml2_11_frozen", "3D frozen geometry: free amplitudes vs amplitudes from PointMamba / MLP / narrow MLP. " + T1,
     [test(s, f"frozen_{v}_{s}", ["gaussians"], extra=["--freeze_geometry"] + x) for v, x in FROZEN for s in SNR]),
]


def wall(runs, gpus=2):
    """Session length if each run goes to the GPU that is free first, tuning before the runs that read it."""
    free, done = [0.0] * gpus, {}
    for r in runs:
        need = [done[m] for x in r["args"] for m in re.findall(r"TUNED/([^/]+)/", x) if m in done]
        g = free.index(min(free))
        free[g] = max([free[g]] + need) + r["est_min"]
        done[r["name"]] = free[g]
    return max(free)


def main():
    total = 0
    for name, desc, runs in SESSIONS:
        w = wall(runs)
        total += w
        with open(os.path.join(ROOT, "configs", f"{name}.json"), "w") as f:
            json.dump({"description": desc, "est_hours_2gpu": round(w / 60, 1), "runs": runs}, f, indent=1)
        print(f"{name:24s} {w / 60:5.1f} h  {len(runs)} runs  {desc[:80]}")
    print(f"{'total':24s} {total / 60:5.1f} h of Kaggle quota (T4 x2)")


if __name__ == "__main__":
    main()
