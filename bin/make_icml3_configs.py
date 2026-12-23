#!/usr/bin/env python3
"""Run lists for the two new ideas (Dec 22 2026): fractional-order memory and a neural operator trained across flows.

    python bin/make_icml3_configs.py            # writes configs/icml3_*.json and prints the plan

Same format and runner as icml2_*. est_min is for ONE T4. It is NOT measured: CPU time per step here x the CPU/T4 ratio
of the models already timed on Kaggle (12.5 for MLP and GRU, 28 for Mamba). The first run of each kind replaces it.
Every session is meant to fit one Kaggle session (T4 x2, 11.3 h). The Mamba operators (13, 14) may not: they stop
after 9.5 h with a checkpoint and continue when started again.

Rules fixed before any run
- Fractional memory: 'frac' (order learned) against 'frac1' (same layer, order fixed at 1; everything else equal).
  Prediction: no difference at 21 frames; if there is a gain it grows with length and with missing pixels, and is
  largest when an operator trained on 21 frames runs on 81 or 161.
- An addition succeeds if its paired gain over the 10 official flows is >= 0.5 dB with the 95% CI above 0.
- Transport weights are tuned on 21 frames (validation frames 8 and 16) and kept for the longer and sparser runs."""
import json
import os

from make_icml_configs import ROOT, WIDE, flow_args, wall

FIT = {"gru": 9.5, "frac": 12.6, "frac1": 12.6, "mamba": 18}                                      # 21 frames, transport
FIT81 = {"gru": 24, "frac": 43, "frac1": 43, "mamba": 60}
FIT161 = {"gru": 40, "frac": 75, "frac1": 75}
HOURS = {("conv", "grid"): 2.9, ("mamba", "grid"): 7.8, ("frac", "grid"): 4.9, ("frac1", "grid"): 4.9,
         ("conv", "gauss"): 5.3, ("mamba", "gauss"): 10.0, ("frac", "gauss"): 7.1, ("frac1", "gauss"): 7.1}
SCAN4 = {"grid": 13.7, "gauss": 16.0}
AFTER = {"grid": 0.7, "gauss": 1.8}                                                              # test + refinement


def tuned(kind):
    files = [f"TUNED/tune_{kind}_transport/ns4d/results.csv"]
    return files + ([f"TUNED/tune_{kind}_transport_wide/ns4d/results.csv"] if kind == "gru" else [])


def tune(kind, prior):
    w = ["1", *WIDE] if prior == "transport" else ["0", "0.3", "1", "3"]
    return {"name": f"tune_{kind}_{prior}", "est_min": round(10 * len(w) * (FIT[kind] if prior == "transport" else 5)),
            "args": flow_args(kind) + ["--val_frames", "8", "16", "--seeds", "0"]
            + (["--temporal_reg", "0", "--transport_reg", *w] if prior == "transport" else ["--temporal_reg", *w])}


def final(kind, prior):
    return {"name": f"final_{kind}_{prior}", "est_min": round(30 * (FIT[kind] if prior == "transport" else 5)),
            "args": flow_args(kind) + ["--seeds", "0", "1", "2", "--lambda_per_flow", "--lambda_from",
                                       f"TUNED/tune_{kind}_{prior}/ns4d/results.csv"]
            + (["--transport_reg", "1"] if prior == "transport" else [])}


def longer(kind, frames, ratio="0.1", flows=None, extra=(), tag=""):
    a = flow_args(kind)
    a[a.index("--obs_ratios") + 1] = ratio
    fit = {21: FIT, 81: FIT81, 161: FIT161}[frames][kind] if kind in FIT else 1
    a += ["--frames", str(frames), "--seeds", "0", *extra]
    if frames > 21:
        a += ["--batch_frames", "8", "--transport_pairs", "8"]
    if kind in FIT:
        a += ["--transport_reg", "1", "--lambda_from", *tuned(kind)]
    if flows:
        a += ["--flows", *map(str, flows)]
    name = f"long{frames}_{kind}_obs{ratio}{tag}" + (f"_f{flows[0]}" if flows else "")
    return {"name": name, "est_min": round((len(flows) if flows else 10) * fit), "args": a}


EVAL = ["0.1:21:200:0", "0.05:21:200:0", "0.02:21:200:0", "0.1:81:200:0", "0.1:161:200:0", "0.05:81:200:0",
        "0.1:21:100:0", "0.1:21:1000:0", "0.1:21:200:0.05"]


def op(spatial, temporal, output, seed=0, extra=()):
    h = SCAN4[output] if spatial == "scan4" else HOURS[(temporal, output)]
    est = 60 * (h + AFTER[output])
    if temporal == "mamba":                                   # may not fit a Kaggle session: stops with a checkpoint
        extra, est = (*extra, "--op_max_hours", "9.5"), min(est, 580)
    return {"name": f"op_{spatial}_{temporal}_{output}_s{seed}", "est_min": round(est),
            "args": ["--task", "ns_operator", "--samples", "10", "--op_spatial", spatial, "--op_temporal", temporal,
                     "--op_output", output, "--op_steps", "30000", "--seeds", str(seed), "--op_eval", *EVAL, *extra]}


FR = ("frac", "frac1")
HALVES = (list(range(5)), list(range(5, 10)))
SESSIONS = [
    ("icml3_01_frac_tune", "Fractional memory, 21 frames: transport weights.", [tune(k, "transport") for k in FR]),
    ("icml3_02_frac_final", "Fractional memory, 21 frames: finals, 3 seeds. Needs icml3_01.",
     [final(k, "transport") for k in FR]),
    ("icml3_03_long81", "81 frames, 10% observed: learned order against order 1. Needs icml3_01.",
     [longer(k, 81) for k in FR]),
    ("icml3_04_long81_5pct", "81 frames, 5% observed. Needs icml3_01.", [longer(k, 81, "0.05") for k in FR]),
    ("icml3_05_long81_2pct", "81 frames, 2% observed. Needs icml3_01.", [longer(k, 81, "0.02") for k in FR]),
    ("icml3_06_long161_a", "161 frames, 10% observed, flows 0-4. Needs icml3_01.",
     [longer(k, 161, flows=HALVES[0]) for k in FR]),
    ("icml3_07_long161_b", "161 frames, 10% observed, flows 5-9. Needs icml3_01.",
     [longer(k, 161, flows=HALVES[1]) for k in FR]),
    ("icml3_08_long_baselines", "GRU and interpolation on the longer and sparser settings. Needs icml2_02 and icml2_02b.",
     [longer("gru", 161), longer("gru", 81), longer("gru", 81, "0.05"), longer("gru", 81, "0.02")]
     + [longer(k, T, r) for k in ("interp", "interp_tr") for T, r in ((81, "0.1"), (81, "0.05"), (81, "0.02"), (161, "0.1"))]),
    ("icml3_09_long_mamba", "Mamba on 81 frames. Needs icml2_08.", [longer("mamba", 81, flows=f) for f in HALVES]),
    ("icml3_10_op_first", "Neural operator, first look: Fourier + convolution in time, pixels and Gaussians.",
     [op("fourier", "conv", o) for o in ("grid", "gauss")]),
    ("icml3_11_op_frac_grid", "Operator with fractional memory against order 1, pixel output.",
     [op("fourier", k, "grid") for k in FR]),
    ("icml3_12_op_frac_gauss", "Operator with fractional memory against order 1, Gaussian output.",
     [op("fourier", k, "gauss") for k in FR]),
    ("icml3_13_op_mamba", "Operator, Fourier + Mamba (FR-Mamba idea).",
     [op("fourier", "mamba", o) for o in ("grid", "gauss")]),
    ("icml3_14_op_scan4", "Operator, four-direction Mamba scans (inspired by GeoMaNO). Longer than a Kaggle session: it stops "
     "after 9.5 h with a checkpoint; attach the output and run it again.", [op("scan4", "mamba", o) for o in ("grid", "gauss")]),
    ("icml3_15_op_frac_grid_s1", "Second seed.", [op("fourier", k, "grid", 1) for k in FR]),
    ("icml3_16_op_frac_grid_s2", "Third seed.", [op("fourier", k, "grid", 2) for k in FR]),
    ("icml3_17_op_frac_gauss_s1", "Second seed.", [op("fourier", k, "gauss", 1) for k in FR]),
    ("icml3_18_op_frac_gauss_s2", "Third seed.", [op("fourier", k, "gauss", 2) for k in FR]),
    ("icml3_19_frac_smooth", "Without transport: completes the transport x memory x operator x representation table.",
     [tune(k, "smooth") for k in FR] + [final(k, "smooth") for k in FR]),
    ("icml3_20_generic", "GRU and interpolation at Reynolds 100 and 1000 and with 5% noise. Needs icml2_02, 02b.",
     [longer("gru", 21, extra=e, tag=t) for e, t in ((("--reynolds", "100"), "_re100"), (("--reynolds", "1000"), "_re1000"),
                                                     (("--ns_noise", "0.05"), "_noise"))]
     + [longer(k, 21, extra=e, tag=t) for k in ("interp", "interp_tr") for e, t in
        ((("--reynolds", "100"), "_re100"), (("--reynolds", "1000"), "_re1000"), (("--ns_noise", "0.05"), "_noise"))]),
]


def main():
    gpu = {"fractional": 0, "operator": 0}
    for name, desc, runs in SESSIONS:
        w, g = wall(runs) / 60, sum(r["est_min"] for r in runs) / 60
        gpu["operator" if "_op_" in name else "fractional"] += g
        with open(os.path.join(ROOT, "configs", f"{name}.json"), "w") as f:
            json.dump({"description": desc, "est_hours_2gpu": round(w, 1), "runs": runs}, f, indent=1)
        print(f"{name:28s} {w:5.1f} h on 2 GPUs {g:6.1f} GPU-h  {len(runs):2d} runs  {desc[:70]}")
    gpu["operator"] += 13.7 + 0.7 + 16.0 + 1.8 + 11.8 - 3 * 580 / 60          # the part of the Mamba runs after 9.5 h
    print({k: round(v) for k, v in gpu.items()}, "GPU-hours on a T4 (estimate)")


if __name__ == "__main__":
    main()
