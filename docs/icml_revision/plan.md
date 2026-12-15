# ICML revision: plan, pre-registered readings, and run sessions

Advisor feedback of 15 Dec 2026. Branch `icml-revisions`. Configs: `python bin/make_icml_configs.py`.
Notebook: `notebooks/kaggle_icml.ipynb` (set `SESSION`). Analysis: `python bin/icml_report.py <output folders>`.

## 1. Pre-registered interpretation (fixed before any run; to be sent to the advisor)

**Protocol.** BBBC024 volumes 0–1 tune every arm separately at each noise level (sparsity weight l1 ∈ {0.1, 0.3, 1}
× TV weight; grid TV ∈ {0, 0.01 … 3}, Gaussian TV over four values bracketing the grid's optimum). Volumes 2–11
are the test set. There are four arms: grid, grid+TV, Gaussians, Gaussians+TV. TV is the same anisotropic TV as
the grid's, applied to the rendered bounded field. Gaussians are swept over 1,500 / 3,000 / 5,500 / 13,455 /
25,000 primitives (16.5k–275k DOF), and the grid over 8k / 20k / 66k / 524k DOF. The primary statistic is the
paired difference (Gaussians+TV − full-resolution grid+TV) over the 10 test volumes, with a t 95% CI, at each
size and both SNRs.

**Readings.**
- **(A) Representation wins.** At both SNRs, at least one size has the CI entirely above 0. *Written sentence:*
  "With the same edge prior, tuned the same way, bounded Gaussians reconstruct more accurately than a voxel grid
  while using k× fewer degrees of freedom; the representation, not only the prior, contributes." The title stays.
- **(B) Prior is the mechanism.** TV improves the Gaussians (Gaussians+TV − Gaussians, CI > 0 at the reference
  size at both SNRs), but the CI against grid+TV is entirely below 0 at every size and both SNRs. *Written
  sentence:* "The edge prior, not the representation, is the mechanism: TV improves Gaussians by x dB, but on
  piecewise-constant objects the grid is the better substrate for it at every DOF we tested." The title changes
  to put the prior first.
- **(C) Mixed.** Any other pattern, e.g. the CI straddles 0, or Gaussians win at 34 dB and lose at 20 dB.
  *Written sentence:* "With matched priors the two substrates are statistically indistinguishable [at DOF ≥ …
  / at high SNR]; the Gaussian representation is a compression choice, not an accuracy gain." This reading is
  reported as stated, without choosing a favourable SNR.
- If TV does **not** improve the Gaussians (CI of the TV gain ≤ 0), we report that the grid's edge prior does
  not transfer to the parameterisation. The B sentence then becomes "the grid's advantage is the prior–substrate
  pairing".

**Smooth objects (item 2).** These are the masks blurred with an isotropic Gaussian, σ = 2 voxels, with the
same protocol and their own tuning. *Prediction:* the gap (grid+TV − Gaussians+TV) is smaller on smooth objects
than on binary ones at both SNRs, and may reverse. If it holds, the claim is that the best substrate depends on
which prior matches the object class. If not, we report that the grid's advantage does not depend on edges.

**Frozen geometry (item 3).** Positions, scales and rotations are fixed at their grid initialisation, with
5,500 Gaussians and no densification. Arms: free amplitudes; amplitudes emitted by PointMamba (87.6k
parameters), by a per-Gaussian MLP (15.2k), and by a narrow MLP (1.5k). Only the narrow MLP has fewer parameters
than outputs (5,500), so only it restricts the reachable set by counting. *Prediction from the restriction
argument:* PointMamba and MLP-64 equal free amplitudes, and only the narrow MLP can differ. In flow, the shared
network has 69k parameters for about 252k outputs (2,000 Gaussians × 6 × 21 frames), so it does restrict. The
plain-Gaussian control at 13,455 primitives (= 5,500 + 88k/11) is part of the DOF sweep.

## 2. Sessions (T4 estimates from the November run times)

| Session | h | Content |
|---|---|---|
| icml_01_tune3d | 9.3 | tuning, both SNRs |
| icml_02_ref | 7.5 | four arms at 5,500, both SNRs |
| icml_03_sweep_small | 9.5 | 1,500 / 3,000 Gaussians; coarse grids |
| icml_04 / 05 | 7.5 + 7.5 | 13,455 Gaussians, SNR 34 / 20 |
| icml_06_flow | 6.9 | per-flow λ for MLP, GRU, bidirectional GRU (68.7k params), 3 seeds |
| icml_07a / b | 8.0 + 8.0 | frozen geometry, SNR 34 / 20 |
| icml_08 / 09 | 8.4 + 8.4 | smooth objects, SNR 34 / 20 |
| icml_10–13 | 4 × 6.7 | 25,000 Gaussians (largest DOF) |
| icml_14–16 | 6.1 + 6.1 + 9.2 | Mamba per-flow λ and finals |
| **total** | **≈129** | priority 1 alone (01–05, 10–13): ≈68 h |

## 3. Facts for the text fixes (from existing results)
- **Data:** BBBC024 v1, set c00 (no clustering), high-SNR, ground-truth **foreground masks**
  (`image-labels_*.ics`, 129 × 565 × 807 voxels). These are BBBC024's own phantoms, made with the simulator of
  Svoboda et al. 2009; we generate nothing with CytoPacq. Preprocessing: the label masks are binarised, the
  central 50% in Y and X is kept, the result is resized trilinearly to 32 × 128 × 128 and min–max normalised.
  Volumes 0–1 are for tuning, 2–11 for testing (sorted file order).
- **PSNR vs SSIM at 20 dB (Table 1):** PointMamba − no network = −0.41 dB PSNR [−0.46, −0.36] but +0.021 SSIM
  [+0.017, +0.024], 10/10 volumes each.
- **Flow metrics (step-1 runs):**

  | | test PSNR | spectrum err | enstrophy ratio | inpainting PSNR |
  |---|---|---|---|---|
  | interpolation | 27.36 | 0.421 | 0.929 | 26.38 |
  | GRU | 26.38 | 0.072 | 0.980 | 26.38 |
  | Mamba | 25.92 | 0.046 | 0.979 | 28.89 |
  | MLP | 23.50 | 0.103 | 0.977 | 24.08 |

  Interpolation's spectrum error is 9.2× Mamba's. Enstrophy agrees: interpolation keeps only 93% of the
  enstrophy, the recurrent nets 98%. Mamba − GRU on spectrum error is −0.026 [−0.053, +0.002] (not significant).
  On inpainting it is +2.51 dB [+1.27, +3.75] (5/5). On the spectrum, Mamba is therefore tied with the GRU, and
  only beats interpolation.
- **Spectrum metric definition:** see `bin/icml_report.py` (flow section).
