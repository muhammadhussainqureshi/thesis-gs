#!/usr/bin/env python3
"""Write the experiment configs for the ICML revision (advisor feedback, Dec 15 2026) as Kaggle-sized sessions.

    python bin/make_icml_configs.py            # writes configs/icml_*.json and prints the session plan

Sessions are in priority order. Each fits a 12 h Kaggle T4 session (estimates from the Nov 27-28 runs:
3D Gaussian fit ~10.7 min at ~5.4k Gaussians, grid fit ~1.1 min; flow MLP 3.1, GRU 3.8, Mamba 36.8 min per run).
Sessions after the first of each block read the tuning runs through TUNED (run_experiments.py --tuned_dir).

Protocol (fixed before running; see docs/icml_revision/plan.md):
- Tuning on BBBC024 volumes 0-1 per noise level, for every arm separately: sparsity weight l1 x TV weight.
  The Gaussians are tuned at the reference size (n_final 5500, as in the November runs) and that (l1, tv)
  is reused across the primitive-count sweep.
- Test on volumes 2-11 (10 volumes), 60 receivers, seed 0.
- Arms: grid (sparsity), grid_tv (sparsity + TV), gaussians (sparsity), gaussians_tv (sparsity + TV on the
  rendered field). Gaussians are initialised from the sparsity grid with the same l1.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SNR = {"s34": "0.02", "s20": "0.1"}                 # noise std relative to rms(y): 34 dB and 20 dB
GRID_TV = ["0", "0.01", "0.03", "0.1", "0.3", "1", "3"]
GAUSS_TV = {"s34": ["0", "0.03", "0.1", "0.3"], "s20": ["0", "0.3", "1", "3"]}   # bracket the grid's optimum
GAUSS_TV_SMOOTH = {"s34": ["0", "0.01", "0.03", "0.1"], "s20": ["0", "0.1", "0.3", "1"]}
L1 = ["0.1", "0.3", "1"]
SIZES = [1500, 3000, 5500, 13455, 25000]           # 13455 = 5500 + the PointMamba's 88k parameters / 11
REF = 5500


def base3d(snr, blur=None):
    a = ["--task", "scatter3d", "--physics", "born3d", "--skip_direct", "--volumes", "VOLUMES", "--crop", "0.5",
         "--receivers", "60", "--noise_rel", SNR[snr], "--bounded", "--init_from_grid"]
    return a + (["--blur_sigma", blur] if blur else [])


def fit_min(n):                                   # one Gaussian fit (3000 iterations), minutes
    return (70 + 500 * n / 5400) / 60


def tune(snr, tag="", blur=None, gtv=GAUSS_TV):
    est = 2 * len(L1) * len(gtv[snr]) * fit_min(REF) + 2 * len(L1) * len(GRID_TV) * 1.1
    return {"name": f"tune{tag}_{snr}", "est_min": round(est),
            "args": base3d(snr, blur) + ["--samples", "2", "--tune_l1", *L1, "--tune_tv", *GRID_TV,
                                         "--tune_tv_gauss", *gtv[snr], "--n_final", str(REF)]}


def test(snr, name, arms, n=REF, start=2, count=10, extra=(), tag="", blur=None, down=("1",)):
    g = sum(a.startswith("grid") for a in arms) * len(down)
    k = sum(a.startswith("gauss") for a in arms)
    est = count * (1.1 + g * 1.1 + k * (fit_min(n) + (1.5 if "--gmamba" in extra else 0)))
    return {"name": name, "est_min": round(est),
            "args": base3d(snr, blur) + ["--samples", str(count), "--vol_start", str(start),
                                         "--tuned_from", f"TUNED/tune{tag}_{snr}/scatter3d/results.csv",
                                         "--arms", *arms, "--n_final", str(n), "--grid_down", *down, *list(extra)]}


def flow(name, deform, est, extra):
    return {"name": name, "est_min": est,
            "args": ["--task", "ns4d", "--obs_ratios", "0.1", "--deform", deform, "--mlp_width", "175",
                     "--gru_hidden", "103", "--gru_bi_hidden", "73", *extra]}


FT = ["--samples", "5", "--val_frames", "8", "16", "--seeds", "0"]       # per-flow tuning: all 5 flows
FF = ["--samples", "5", "--seeds", "0", "1", "2", "--lambda_per_flow"]


def flow_final(kind, est, seeds=("0", "1", "2"), name=None, tuned=None):
    t = tuned or [f"TUNED/tune_{kind}/ns4d/results.csv"]
    ff = ["--samples", "5", "--seeds", *seeds, "--lambda_per_flow"]
    return flow(name or f"final_{kind}", kind, est, ff + ["--lambda_from", *t])


MAMBA_T = ["TUNED/tune_mamba_a/ns4d/results.csv", "TUNED/tune_mamba_b/ns4d/results.csv"]

SESSIONS = [
    ("icml_01_tune3d", "Priority 1, step 1: tune every arm per noise level on volumes 0-1.",
     [tune("s34"), tune("s20")]),
    ("icml_02_ref", "Priority 1: the four arms at the reference size (5500 Gaussians), both noise levels. "
                    "Needs TUNED = output of icml_01_tune3d.",
     [test(s, f"ref_{s}", ["grid", "grid_tv", "gaussians", "gaussians_tv"]) for s in SNR]),
    ("icml_03_sweep_small", "Priority 1: DOF curve, small sizes + coarse grids. Needs TUNED = icml_01.",
     [test(s, f"n{n}_{s}", ["gaussians", "gaussians_tv"], n=n) for s in SNR for n in (1500, 3000)]
     + [test(s, f"griddof_{s}", ["grid", "grid_tv"], down=("2", "3", "4")) for s in SNR]),
    ("icml_04_sweep_13455_s34", "Priority 1: DOF curve at 13455 Gaussians (= Gaussians + PointMamba DOF, item 3's "
                                "plain-Gaussian control), SNR 34. Needs TUNED = icml_01.",
     [test("s34", f"n13455_s34_{st}", ["gaussians", "gaussians_tv"], n=13455, count=5, start=st) for st in (2, 7)]),
    ("icml_05_sweep_13455_s20", "Same at SNR 20. Needs TUNED = icml_01.",
     [test("s20", f"n13455_s20_{st}", ["gaussians", "gaussians_tv"], n=13455, count=5, start=st) for st in (2, 7)]),
    ("icml_06_flow", "Flow fixes: per-flow smoothness weight for MLP, GRU, bidirectional GRU; finals with 3 seeds.",
     [flow(f"tune_{k}", k, e, FT + ["--temporal_reg", "0", "0.3", "1", "3"]) for k, e in
      (("mlp", 62), ("gru", 75), ("gru_bi", 100))] +
     [flow_final(k, e) for k, e in (("mlp", 46), ("gru", 56), ("gru_bi", 75))] +
     [flow("baseline_interp", "interp", 2, ["--samples", "5"])]),
    ("icml_07a_amp_s34", "Item 3: frozen geometry, s34. Free amplitudes (no net) vs a network that emits the "
                       "amplitudes (PointMamba 87.6k, MLP 15.2k, narrow MLP 1.5k params). Needs TUNED = icml_01.",
     [test("s34", f"frozen_{v}_s34", ["gaussians"], extra=["--freeze_geometry"] + x)
      for v, x in (("free", []), ("pointmamba", ["--gmamba", "pointmamba", "--gm_amp_only"]),
                   ("mlp", ["--gmamba", "mlp", "--gm_amp_only"]),
                   # 1.5k parameters < 5500 amplitudes: the only arm that restricts the reachable set by counting
                   ("mlp16", ["--gmamba", "mlp", "--gm_amp_only", "--gm_d_model", "16"]))]),
    ("icml_07b_amp_s20", "Item 3: frozen geometry, s20. Free amplitudes (no net) vs a network that emits the "
                       "amplitudes (PointMamba 87.6k, MLP 15.2k, narrow MLP 1.5k params). Needs TUNED = icml_01.",
     [test("s20", f"frozen_{v}_s20", ["gaussians"], extra=["--freeze_geometry"] + x)
      for v, x in (("free", []), ("pointmamba", ["--gmamba", "pointmamba", "--gm_amp_only"]),
                   ("mlp", ["--gmamba", "mlp", "--gm_amp_only"]),
                   # 1.5k parameters < 5500 amplitudes: the only arm that restricts the reachable set by counting
                   ("mlp16", ["--gmamba", "mlp", "--gm_amp_only", "--gm_d_model", "16"]))]),
    ("icml_08_smooth_s34", "Item 2: smooth objects (masks blurred, sigma 2 voxels), SNR 34: tune + four arms.",
     [tune("s34", "_smooth", "2", GAUSS_TV_SMOOTH),
      test("s34", "smooth_ref_s34", ["grid", "grid_tv", "gaussians", "gaussians_tv"], tag="_smooth", blur="2")]),
    ("icml_09_smooth_s20", "Item 2: smooth objects, SNR 20: tune + four arms.",
     [tune("s20", "_smooth", "2", GAUSS_TV_SMOOTH),
      test("s20", "smooth_ref_s20", ["grid", "grid_tv", "gaussians", "gaussians_tv"], tag="_smooth", blur="2")]),
    ("icml_10_sweep_25000_s34", "DOF curve, largest size (25000), SNR 34, first half. Needs TUNED = icml_01.",
     [test("s34", "n25000_s34_2", ["gaussians", "gaussians_tv"], n=25000, count=5, start=2)]),
    ("icml_11_sweep_25000_s34b", "Second half.",
     [test("s34", "n25000_s34_7", ["gaussians", "gaussians_tv"], n=25000, count=5, start=7)]),
    ("icml_12_sweep_25000_s20", "DOF curve, largest size, SNR 20, first half.",
     [test("s20", "n25000_s20_2", ["gaussians", "gaussians_tv"], n=25000, count=5, start=2)]),
    ("icml_13_sweep_25000_s20b", "Second half.",
     [test("s20", "n25000_s20_7", ["gaussians", "gaussians_tv"], n=25000, count=5, start=7)]),
    ("icml_14_mamba_tune", "Flow: Mamba per-flow smoothness tuning, weights 0 and 0.3 (5 flows).",
     [flow("tune_mamba_a", "mamba", 368, FT + ["--temporal_reg", "0", "0.3"])]),
    ("icml_15_mamba_tune_b", "Flow: Mamba per-flow tuning, weights 1 and 3.",
     [flow("tune_mamba_b", "mamba", 368, FT + ["--temporal_reg", "1", "3"])]),
    ("icml_16_mamba_final", "Flow: Mamba finals with the per-flow weight, 3 seeds. Needs TUNED = icml_14 + icml_15.",
     [flow_final("mamba", 368, ("0", "1"), "final_mamba_s01", MAMBA_T),
      flow_final("mamba", 184, ("2",), "final_mamba_s2", MAMBA_T)]),
]


def main():
    total = 0
    for name, desc, runs in SESSIONS:
        est = sum(r["est_min"] for r in runs)
        total += est
        with open(os.path.join(ROOT, "configs", f"{name}.json"), "w") as f:
            json.dump({"description": desc, "est_min_total": est, "runs": runs}, f, indent=1)
        print(f"{name:28s} {est / 60:5.1f} h  {len(runs)} runs  {desc[:70]}")
    print(f"{'total':28s} {total / 60:5.1f} h (T4)")


if __name__ == "__main__":
    main()
