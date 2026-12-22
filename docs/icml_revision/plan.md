# ICML revision: plan, pre-registered readings, and run sessions

Advisor feedback of 15 Dec 2026. Branch `icml-revisions`. Configs: `python bin/make_icml_configs.py`.
Notebook: `notebooks/kaggle_icml.ipynb` (set `SESSION`). Analysis: `python bin/icml_report.py <output folders>`.

## 1. Pre-registered interpretation (fixed before any run; to be sent to the advisor)

**Protocol.** BBBC024 volumes 0–1 tune every arm separately at each noise level (sparsity weight l1 ∈ {0.1, 0.3, 1}
× TV weight; grid TV ∈ {0, 0.01 … 3}, Gaussian TV over four values bracketing the grid's optimum). Volumes 2–11
are the test set. There are four main arms: grid, grid+TV, Gaussians, Gaussians+TV (plus no-prior and TV-only arms, section 2). TV is the same anisotropic TV as
the grid's, applied to the rendered bounded field. Gaussians are swept over 1,500 / 3,000 / 5,500 / 13,455
primitives (16.5k–148k DOF; 25,000 was dropped on Dec 21 for GPU time), and the grid over 8k / 20k / 66k / 524k DOF. The primary statistic is the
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

## 2. Second review (Dec 21) and what was added

| Point | Answer |
|---|---|
| L1 and TV on the bounded Gaussians, one at a time | Full factorial {none, L1, TV, L1+TV} on **both** substrates, each arm tuned separately (`--tune_l1 0 ...`, arms `*_none`, `*_tvonly`) |
| FR-Mamba, or soften the Mamba claim | Both. `--deform fr_mamba` (our adaptation, 69,261 parameters; no public code found); the text now says Mamba misses the pre-registered margin, not that it equals the GRU |
| Data unclear, "half used" | Correct: 5 of the 10 InverseBench Navier-Stokes test flows were used. New runs use all 10. New data section and table in the paper |
| A study, not a method | Self-induced transport prior (`transport.py`, `--transport_reg`): each rendered vorticity frame must be carried into the next by the velocity it induces itself. Acts on Gaussians and on a pixel grid (`--deform grid`) alike |

TV on a rendered Gaussian field is not new (R2-Gaussian; DGR, ICCV 2025), so it cannot be the method contribution.
The closest work to the transport prior is LagrangianSplats (SIGGRAPH 2026), which advects Gaussians with a separately
parameterised divergence-free velocity; ours has no velocity parameters and is used as a controlled factor.

**Prediction for the flow runs** (fixed Dec 21, after the pilot below and before any run on InverseBench flows). For every
network and for the grid: transport - smoothness > 0 on test PSNR, t 95% CI over the 10 flows above 0. The spread between
networks under one prior is smaller than the difference between the priors. If the grid with transport beats every
Gaussian model, we say so: the prior is then the contribution and the Gaussian representation is not.

**Pilot (CPU, 2 flows made with the same equations but our own random initial fields; not for the paper).** Test PSNR:
interpolation 27.29 / 24.21, transported interpolation 28.85 / 25.87, grid + transport (weight 1, 1000 iterations)
30.52 / 29.34 dB; spectrum error 0.42 / 0.44 -> 0.057 / 0.057. These used torch's bicubic sampler, since replaced by an exact one.
Whether the **Gaussians** gain as much is open: the CPU runs stopped after 1000 iterations with the MLP, underfitted, at
19.42 (smoothness) and 19.56 dB (transport). `icml2_00_check` answers this on two InverseBench flows in about an hour.

## 2b. Sessions ("GPU T4 x2": two runs side by side, half the quota)

| Session | h | Content |
|---|---|---|
| icml2_00_check | 1.2 | First look on 2 flows and T4 timings; send the result before the long sessions |
| icml2_01_tune3d | 6.2 | 3D: tune the prior factorial (none / l1 / TV / l1+TV) on both substrates, both noise levels. |
| icml2_02_flow_tune | 11.3 | Flow, all 10 flows: per-flow weights for smoothness and for transport; MLP, GRU, grid. |
| icml2_02b_transport_wide | 3.9 | Flow, all 10 flows: transport weights 3 and 10 for GRU, MLP, grid (added Dec 22, see below). |
| icml2_03_flow_final | 8.8 | Flow finals, 3 seeds. Needs the outputs of icml2_02 and icml2_02b. |
| icml2_04_ref3d | 7.3 | 3D: all eight arms on the ten test volumes at 5500 Gaussians, both noise levels. Needs the output of icml2_01. |
| icml2_05_frmamba_tune | 7.7 | Flow: FR-Mamba-style deformation, per-flow weights for both priors. |
| icml2_06_sweep_small | 4.8 | 3D size curve: 1500 / 3000 Gaussians and coarse grids. Needs the output of icml2_01. |
| icml2_07_sweep_13455 | 7.5 | 3D size curve: 13455 Gaussians (5500 + the PointMamba's 88k parameters / 11), the plain-Gaussian control. Needs the output of icml2_01. |
| icml2_08_mamba_tune | 7.7 | Flow: Mamba, per-flow weights for both priors. |
| icml2_09_mamba_final | 6.8 | Flow finals for Mamba and FR-Mamba, 1 seed x 10 flows. Needs icml2_05 and icml2_08. |
| icml2_10_smooth | 8.4 | 3D smooth objects (masks blurred, sigma 2 voxels): tuning and four arms, both noise levels. |
| icml2_11_frozen | 8.0 | 3D frozen geometry: free amplitudes vs amplitudes from PointMamba / MLP / narrow MLP. Needs the output of icml2_01. |
| total | 89.5 | **all** |

**Change to the plan, Dec 22 (made while icml2_02 was running).** The transport range {0.03, 0.1, 0.3, 1} is extended with
{3, 10}. Reason: on the first two flows the *validation* PSNR of GRU and MLP was highest at 1, the edge of the range, and
still rising. The weight is still chosen per flow on validation frames only; the finals read both tuning files. The
FR-Mamba and Mamba ranges (0.1, 1) will be revisited once icml2_02b shows where the optimum lies.

Hours are estimates. Measured on a T4 (minutes per flow): with transport MLP 8.7, GRU 9.5, FR-Mamba 17, grid 1; with
smoothness MLP 3.2, GRU 3.6, Mamba 14. The Mamba and FR-Mamba sessions should therefore finish earlier than listed.

Status and results so far: [`results/2026-12-22_icml2/`](../../results/2026-12-22_icml2/README.md).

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

  Interpolation's spectrum error is 9.1× Mamba's. Enstrophy agrees: interpolation keeps only 93% of the
  enstrophy, the recurrent nets 98%. Mamba − GRU on spectrum error is −0.026 [−0.053, +0.002] (not significant).
  On inpainting it is +2.51 dB [+1.27, +3.75] (5/5). On the spectrum, Mamba is therefore tied with the GRU, and
  only beats interpolation.
- **Spectrum metric definition:** see `bin/icml_report.py` (flow section).
