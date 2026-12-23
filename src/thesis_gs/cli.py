"""thesis-gs command line: Gaussian Splatting for physical inverse problems (InverseBench data).

Tasks:
  scatter2d : 2D Gaussians reconstruct InverseBench cell images from scattered-field measurements.
  scatter3d : 3D Gaussians reconstruct 3D cell volumes, with the 2D operator per slice (--physics slice)
              or true 3D Born scattering with sensors on a sphere (--physics born3d).
  ns4d      : 4D Gaussian Splatting (2D + time) on Navier-Stokes vorticity; deformation MLP / Mamba / static.

  ns_operator : a neural operator trained on many Navier-Stokes flows, then refined on each test flow.

Usage:  python -m thesis_gs --task all --data_dir data --out outputs      (add --quick for a smoke test)
"""
import argparse
import json
import os
import time

import torch

from .ns4d import run_ns4d
from .ns_operator import run_ns_operator
from .operators import OUTPUT, SPATIAL, TEMPORAL
from .scatter import run_scatter
from .utils import log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="all", choices=["scatter2d", "scatter3d", "ns4d", "ns_operator", "all"])
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--data_dir", default="data", help="where the CaltechDATA zips are (or will be downloaded)")
    ap.add_argument("--local_dir", default="/tmp/thesis_data", help="fast local folder for unzipped data")
    ap.add_argument("--ib_dir", default="/tmp/InverseBench", help="InverseBench clone (cloned if missing)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--n_gauss", type=int, default=None, help="max Gaussians (default 2000 2D / 8000 3D / 2000 4D)")
    ap.add_argument("--window", type=int, default=None, help="local window half-size (default 8 / 6 / 10)")
    # scattering
    ap.add_argument("--receivers", type=int, nargs="+", default=[360, 180, 60])
    ap.add_argument("--noise", type=float, default=1e-4, help="measurement noise (benchmark: 1e-4)")
    ap.add_argument("--volumes", default=None, help="folder with CytoPacq .tif/.npy volumes for scatter3d")
    ap.add_argument("--depth", type=int, default=32, help="number of z-slices for 3D volumes")
    ap.add_argument("--skip_direct", action="store_true")
    ap.add_argument("--crop", type=float, default=0.5, help="central Y/X fraction kept from loaded volumes")
    ap.add_argument("--n_init", type=int, default=None, help="initial Gaussians (default n_gauss/8 2D, /4 3D)")
    ap.add_argument("--densify_add", type=int, default=None, help="Gaussians added per densify step (default n_init/4)")
    ap.add_argument("--densify_until", type=float, default=0.6, help="densify during this fraction of iterations")
    ap.add_argument("--l1", type=float, default=0.0, help="sparsity weight on the mean of the Gaussian field (physics fit)")
    ap.add_argument("--physics", default="slice", choices=["slice", "born3d"],
                    help="scatter3d forward model: InverseBench 2D operator per z-slice, or true 3D Born scattering")
    ap.add_argument("--transmitters", type=int, default=60, help="transmitters on the sphere (born3d only)")
    ap.add_argument("--noise_rel", type=float, default=None,
                    help="noise std relative to rms(y); default 0.02 for born3d (~ InverseBench 2D SNR), else --noise is used")
    ap.add_argument("--gauss_beta", type=float, default=1.0,
                    help="kernel exponent: 1 = Gaussian, >1 = generalised Gaussian with sharper edges")
    ap.add_argument("--bounded", action="store_true",
                    help="bounded density f = 1 - exp(-sum of Gaussians), in [0, 1) like the clipped grid")
    ap.add_argument("--init_from_grid", action="store_true",
                    help="initialise Gaussians from the grid reconstruction (Gaussians then compress and refine it)")
    ap.add_argument("--gmamba", default="none", choices=["none", "mlp", "random", "hilbert", "pointmamba"],
                    help="PointMamba over the Gaussians (per scene): network type / serialisation of the patches")
    ap.add_argument("--gm_residual", action="store_true",
                    help="give the PointMamba tokens the back-projected measurement residual at each Gaussian")
    ap.add_argument("--skip_grid", action="store_true", help="skip the pixel/voxel baseline (e.g. when already run)")
    ap.add_argument("--grid_l1", type=float, default=0.0, help="same sparsity weight for the pixel/voxel baseline")
    ap.add_argument("--grid_tv", type=float, nargs="*", default=[],
                    help="extra grid baselines with total-variation weight(s) (same sparsity as --grid_l1)")
    ap.add_argument("--grid_tv_from", default=None,
                    help="tuning results.csv: use the TV weight with the best PSNR on the tuning volumes")
    ap.add_argument("--skip_gauss", action="store_true", help="run only the grid baselines (e.g. to tune TV)")
    ap.add_argument("--tune_l1", type=float, nargs="*", default=None,
                    help="tuning mode: sparsity weights to try (grid and Gaussians, crossed with --tune_tv)")
    ap.add_argument("--tune_tv", type=float, nargs="*", default=None, help="tuning mode: TV weights (0 = no TV)")
    ap.add_argument("--tune_tv_gauss", type=float, nargs="*", default=None,
                    help="tuning mode: TV weights for the Gaussians if different from --tune_tv (fits are 10x slower)")
    ap.add_argument("--tuned_from", default=None,
                    help="tuning results.csv: run the four arms (grid, grid_tv, gaussians, gaussians_tv) with their own "
                         "best (l1, tv) on the tuning volumes")
    ap.add_argument("--arms", nargs="*", default=None, choices=["grid", "grid_tv", "grid_none", "grid_tvonly",
                                                            "gaussians", "gaussians_tv", "gaussians_none",
                                                            "gaussians_tvonly"],
                    help="with --tuned_from: which arms to run (default all four)")
    ap.add_argument("--grid_down", type=int, nargs="+", default=[1],
                    help="grid arms: unknowns on a grid this many times coarser per axis (DOF sweep)")
    ap.add_argument("--n_final", type=int, default=None,
                    help="Gaussian arms: number of Gaussians after densification (sets n_init, densify_add, n_gauss)")
    ap.add_argument("--freeze_geometry", action="store_true",
                    help="Gaussian arms: positions/scales/rotations fixed at initialisation, no densification")
    ap.add_argument("--gm_amp_only", action="store_true",
                    help="with --gmamba and --freeze_geometry: the network emits the amplitudes, nothing else is free")
    ap.add_argument("--gm_d_model", type=int, default=64,
                    help="width of the PointMamba / per-Gaussian MLP (small = fewer parameters than outputs)")
    ap.add_argument("--blur_sigma", type=float, default=0.0,
                    help="smooth object class: Gaussian blur (std in voxels) of the loaded volumes")
    ap.add_argument("--vol_start", type=int, default=0, help="skip the first volumes (kept for tuning)")
    # Navier-Stokes 4D
    ap.add_argument("--frames", type=int, default=21)
    ap.add_argument("--frame_dt", type=float, default=0.05)
    ap.add_argument("--obs_ratios", type=float, nargs="+", default=[1.0, 0.1])
    ap.add_argument("--ns_noise", type=float, default=0.0)
    ap.add_argument("--deform", nargs="+", default=["mlp", "mamba"], choices=["mlp", "gru", "gru_bi", "mamba", "mamba_bi", "frac", "frac1", "mamba_st", "mamba_vel", "mamba_st_vel", "static",
                             "interp", "interp_tr", "grid", "fr_mamba"])
    ap.add_argument("--transport_reg", type=float, nargs="+", default=[0.0],
                    help="weight(s) of the self-induced transport prior on the rendered vorticity (transport.py)")
    ap.add_argument("--transport_pairs", type=int, default=4, help="consecutive frame pairs per iteration for that prior")
    ap.add_argument("--fr_d_model", type=int, default=45, help="width of the FR-Mamba-style deformation")
    ap.add_argument("--grid_init", default="interp", choices=["interp", "zeros"], help="start of the flow pixel grid")
    ap.add_argument("--lr_grid", type=float, default=0.01)
    ap.add_argument("--batch_frames", type=int, default=4)
    ap.add_argument("--temporal_reg", type=float, nargs="+", default=[0.0],
                    help="weight(s) of the deformation smoothness term over time; several = one run each")
    ap.add_argument("--lambda_from", nargs="+", default=None,
                    help="tuning results.csv: use, per deformation, the weight with the best validation PSNR")
    ap.add_argument("--val_frames", type=int, nargs="*", default=[],
                    help="training frames moved to a validation split (for choosing the weight)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="initialisation seeds (default: 0)")
    ap.add_argument("--mlp_width", type=int, default=128, help="hidden width of the deformation MLP")
    ap.add_argument("--gru_hidden", type=int, default=103, help="hidden size of the deformation GRU")
    ap.add_argument("--gru_bi_hidden", type=int, default=73,
                    help="hidden size per direction of the bidirectional GRU (73 -> 68.7k params vs 68.9k for the GRU)")
    ap.add_argument("--lambda_per_flow", action="store_true",
                    help="with --lambda_from: choose the smoothness weight per flow on that flow's validation frames")
    ap.add_argument("--lr_gauss", type=float, default=0.01)
    ap.add_argument("--lr_net", type=float, default=1e-3)
    ap.add_argument("--flows", type=int, nargs="*", default=None, help="only these of the --samples flows (to split long runs)")
    ap.add_argument("--reynolds", type=float, default=200.0, help="Reynolds number of the test flows")
    # neural operator
    ap.add_argument("--op_spatial", default="fourier", choices=SPATIAL)
    ap.add_argument("--op_temporal", default="mamba", choices=TEMPORAL)
    ap.add_argument("--op_output", default="grid", choices=OUTPUT)
    ap.add_argument("--op_width", type=int, default=64)
    ap.add_argument("--op_layers", type=int, default=4)
    ap.add_argument("--op_flows", type=int, default=2000, help="training flows (InverseBench training set)")
    ap.add_argument("--op_heldout", type=int, default=90, help="further flows kept out of training, for error bars")
    ap.add_argument("--op_steps", type=int, default=40000)
    ap.add_argument("--op_batch", type=int, default=4, help="flows per step")
    ap.add_argument("--op_decode", type=int, default=8, help="frames per flow that enter the loss in one step")
    ap.add_argument("--op_lr", type=float, default=1e-3)
    ap.add_argument("--op_ratio", type=float, default=0.1, help="share of observed pixels in training")
    ap.add_argument("--op_data_only", action="store_true", help="only make the training flows, then stop")
    ap.add_argument("--op_max_hours", type=float, default=None,
                    help="stop training after this long with a checkpoint (exit code 3); the same command continues it")
    ap.add_argument("--op_eval", nargs="*", default=["0.1:21:200:0"],
                    help="test settings ratio:frames:Reynolds:noise; the first one is also refined on each flow")
    ap.add_argument("--op_refine_iters", type=int, default=500)
    ap.add_argument("--quick", action="store_true", help="tiny settings for a smoke test")
    ap.add_argument("--quick_iters", type=int, default=40)
    args = ap.parse_args()

    if args.gm_amp_only and not args.freeze_geometry:
        ap.error("--gm_amp_only needs --freeze_geometry")
    if args.quick:
        args.samples, args.iters = 1, args.quick_iters
        args.receivers, args.depth, args.frames = [360, 60], 16, 6
        args.obs_ratios, args.flows = args.obs_ratios[:1] if args.task == "ns4d" else [0.1], None
        args.val_frames = [4] if args.val_frames else []
        args.op_flows, args.op_heldout, args.op_steps, args.op_batch, args.op_decode = 3, 1, 12, 2, 2
        args.op_width, args.op_layers, args.op_refine_iters = 16, 1, 5
        args.op_eval = [":".join([e.split(":")[0], str(min(int(e.split(":")[1]), n))] + e.split(":")[2:])
                        for e, n in zip(args.op_eval, [6, 9, 9, 9, 9, 9, 9])]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "run_config.json"), "w") as f:
        json.dump(vars(args), f, indent=1)
    log(f"device={args.device}  task={args.task}  out={args.out}")
    if args.device == "cpu" and not args.quick:
        log("WARNING: running on CPU will be very slow. In Colab: Runtime -> Change runtime type -> T4 GPU.")

    tasks = ["scatter2d", "scatter3d", "ns4d"] if args.task == "all" else [args.task]
    user_n, user_w = args.n_gauss, args.window
    for task in tasks:
        defaults = {"scatter2d": (2000, 8), "scatter3d": (8000, 6), "ns4d": (2000, 10), "ns_operator": (2000, 10)}[task]
        args.n_gauss = user_n or (defaults[0] // (10 if args.quick else 1))
        args.window = user_w or defaults[1]
        t0 = time.time()
        if task == "scatter2d":
            run_scatter(args, 2)
        elif task == "scatter3d":
            run_scatter(args, 3)
        elif task == "ns_operator":
            run_ns_operator(args)
        else:
            run_ns4d(args)
        log(f"===== {task} finished in {(time.time() - t0) / 60:.1f} min. Results in {os.path.join(args.out, task)}")



if __name__ == "__main__":
    main()
