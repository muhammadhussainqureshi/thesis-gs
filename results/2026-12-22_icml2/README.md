# ICML revision runs: status and preliminary results

Last updated: Dec 23, 2026, 19:00 PT. Code: `e2041df` (`icml2_02b`: `c6e54e7`), PyTorch 2.11. Kaggle GPU T4 x2, private notebooks.
Numbers are PSNR in dB, copied from the run logs. **Preliminary:** one seed, few flows or volumes, no confidence
intervals. The CSV files will be added here when the sessions are complete.

| Session | Status |
|---|---|
| `icml2_00_check` | done (1.0 h) |
| `icml2_01_tune3d` | done (6.1 h) |
| `icml2_02_flow_tune` | done (10.4 h) |
| `icml2_04_ref3d` | done (7.0 h) |
| `icml2_02b_transport_wide` | done (3.4 h) |
| `icml2_03_flow_final`, `icml2_05_frmamba_tune` | next |
| 06 to 11 | waiting |

## Flow, first look (`icml2_00_check`)
Test frames, 10% of the pixels observed, flow 0 / flow 1, seed 0. Prior weights not tuned.

| Model | Smoothness | Transport 0.3 |
|---|---|---|
| MLP + Gaussians | 24.15 / 22.90 | 27.38 / 26.69 |
| GRU + Gaussians | 26.72 / 25.19 | 29.83 / 29.44 |
| Mamba + Gaussians | 25.08 / 24.99 | not run |
| FR-Mamba style + Gaussians | not run | 31.53 / 31.41 |
| Pixel grid | not run | 31.55 / 31.38 |
| Interpolation | 27.90 / 27.73 | 29.33 / 29.10 (moved along the flow) |

The transport prior helps both Gaussian models that were run with both priors. The pixel grid ties with the best Gaussian
model, so nothing here shows an advantage of the Gaussian representation for flow.

## Flow, tuning on all 10 flows (`icml2_02_flow_tune`, `icml2_02b_transport_wide`)
Mean test PSNR over the 10 flows, mean validation PSNR in brackets. Seed 0, trained without frames 8 and 16.

| Transport weight | 0.03 | 0.1 | 0.3 | 1 | 3 | 10 |
|---|---|---|---|---|---|---|
| GRU + Gaussians | 25.40 (25.31) | 26.72 (26.50) | 28.44 (28.11) | 29.92 (29.69) | 29.90 (29.89) | 27.24 (27.52) |
| MLP + Gaussians | 22.99 (22.43) | 24.10 (23.50) | 25.45 (24.75) | 26.70 (26.19) | 26.72 (26.58) | 24.25 (24.40) |
| Pixel grid | 31.27 (32.33) | 31.19 (32.22) | 31.17 (32.20) | 31.11 (32.14) | 30.95 (31.99) | 30.47 (31.52) |

| Smoothness, best weight on validation | Test PSNR |
|---|---|
| GRU + Gaussians (0.3) | 24.75 |
| Bidirectional GRU + Gaussians (0.3) | 23.86 |
| MLP + Gaussians (0.3) | 22.25 |
| Pixel grid (0) | 27.05 |
| Interpolation | 27.05 (28.44 when moved along the flow) |

Transport raises every model by 4 to 5 dB. The optimum for the networks lies between 1 and 3, so the range is now wide
enough. The pixel grid with transport is 1.3 dB above the GRU. The FR-Mamba style model tied with the grid on two flows at
an untuned weight (above) and is tuned next with weights 0.3 and 1.

### FR-Mamba style model, transport weight 1 (8 of 10 flows so far, 1 seed)

Test PSNR in dB (validation in brackets). The grid is shown at its best weight, 0.03. Rows: `frmamba_transport_flows.csv`.

| Flow | FR-Mamba style + Gaussians | Pixel grid | GRU + Gaussians |
|---|---|---|---|
| 0 | 32.88 (33.01) | 31.64 (32.72) | 30.85 (30.76) |
| 1 | 32.48 (32.51) | 31.47 (32.54) | 31.02 (30.89) |
| 2 | 31.16 (31.12) | 30.98 (32.03) | 29.11 (28.81) |
| 3 | 31.70 (31.82) | 31.45 (32.57) | 29.63 (29.48) |
| 4 | 32.88 (32.63) | 31.53 (32.52) | 31.44 (30.96) |
| 5 | 32.02 (31.82) | 31.40 (32.43) | 29.78 (29.36) |
| 6 | 32.53 (32.73) | 31.29 (32.32) | 30.53 (30.41) |
| 7 | 29.29 (29.43) | 30.29 (31.34) | 27.06 (27.02) |

Test frames: FR-Mamba above the grid on 7 of 8 flows, mean +0.61 dB (95% CI -0.05 to +1.27). Validation frames: above on 3 of 8,
mean -0.43 dB (-1.08 to +0.22). Spectrum error 0.18 (grid 0.05). Not settled: flows 8 and 9 and more seeds are missing.

## 3D cells, equal priors on both representations
True 3D Born, BBBC024, 60 receivers; 5,500 Gaussians against a 524k-voxel grid.

Tuning volumes (`icml2_01_tune3d`), best Gaussians with TV against best grid with TV. Not a test result: these volumes
were used to pick the weights.

| | Volume 0 | Volume 1 |
|---|---|---|
| 34 dB | 28.39 vs 27.80 | 30.14 vs 29.57 |
| 20 dB | 23.54 vs 22.62 | 25.25 vs 24.37 |

**Test volumes (`icml2_04_ref3d`, complete):** volumes 2-11, every arm at its own tuned weights, seed 0. Mean PSNR:

| | 34 dB | 20 dB |
|---|---|---|
| Grid, no prior | 21.44 | 17.56 |
| Grid, L1 | 26.84 | 18.66 |
| Grid, TV | 28.94 | 23.63 |
| Grid, L1 + TV | 29.03 | 23.69 |
| Gaussians, no prior | 26.18 | 18.08 |
| Gaussians, L1 | 27.60 | 19.33 |
| Gaussians, TV | 29.67 | 24.65 |
| Gaussians, L1 + TV | 29.65 | 24.57 |

Paired differences over the 10 volumes, t 95% CI:

| | 34 dB | 20 dB |
|---|---|---|
| **Gaussians (L1 + TV) - grid (L1 + TV)** | **+0.61 [0.55, 0.67], 10/10** | **+0.88 [0.81, 0.96], 10/10** |
| Gaussians (TV) - grid (TV) | +0.73 [0.66, 0.79], 10/10 | +1.01 [0.93, 1.10], 10/10 |
| Gaussians (L1) - grid (L1) | +0.75 [0.51, 1.00], 10/10 | +0.67 [0.43, 0.90], 10/10 |
| Gaussians: adding TV to L1 | +2.05 [1.93, 2.17], 10/10 | +5.25 [5.11, 5.38], 10/10 |
| Grid: adding TV to L1 | +2.19 [1.83, 2.55], 10/10 | +5.03 [4.67, 5.38], 10/10 |

This meets the pre-registered **reading A** (docs/icml_revision/plan.md): with the same edge prior tuned the same way, the
interval is above 0 at both noise levels, with about 60k parameters against 524k. It replaces the Thesis I reading ("the
TV grid is more accurate"), which compared a grid with TV against Gaussians without it. The prior is still the larger
effect. Limits: one seed, one object class with sharp edges; smooth objects (`icml2_10`) are not tested yet. The Gaussians
start from a grid reconstruction.

## PyTorch version (found and fixed Dec 23)
All results above use PyTorch 2.11. With 2.16 the 3D Gaussian fits first came out about 0.5 dB lower (volume 2, 34 dB: 28.85 and
28.91 against 29.33 and 29.36, two seeds each); the grid did not change. Cause: new Gaussians start with their scale exactly
at the upper bound, and `clamp` passes the gradient at the bound in 2.11 but not in 2.16, so the scales of the initial
Gaussians never moved. `clamp_pass_edge` in `gaussians.py` now fixes the behaviour (test: `tests/test_scale_edge.py`).
Small CPU fit, same seed: 29.29 (2.11) and 29.29 (2.16) with the fix, 29.29 and 25.11 without it.
Full size on GPU with the fix and PyTorch 2.16, volume 2: 29.33 dB at 34 dB and 24.39 dB at 20 dB, the same as with 2.11
(29.32 and 24.39); grid 28.77 and 23.40, unchanged.
