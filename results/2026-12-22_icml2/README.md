# ICML revision runs: status and preliminary results

Last updated: Dec 22, 2026, 16:40 PT. Code: `e2041df`. Kaggle GPU T4 x2, private notebooks.
Numbers are PSNR in dB, copied from the run logs. **Preliminary:** one seed, few flows or volumes, no confidence
intervals. The CSV files will be added here when the sessions are complete.

| Session | Status |
|---|---|
| `icml2_00_check` | done (1.0 h) |
| `icml2_01_tune3d` | done (6.1 h) |
| `icml2_02_flow_tune` | running: transport tuning of GRU and MLP done on all 10 flows, smoothness tuning in progress |
| `icml2_04_ref3d` | done (7.0 h) |
| `icml2_02b_transport_wide` | next |
| 03, 05 to 11 | waiting (03 needs 02 and 02b) |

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

## Flow, transport weight (`icml2_02_flow_tune`, transport part complete)
Test PSNR, with validation PSNR in brackets (the weight is chosen on validation). Seed 0, trained without frames 8 and 16.

| | 0.03 | 0.1 | 0.3 | 1 |
|---|---|---|---|---|
| GRU, flow 0 | 27.15 (27.15) | 28.54 (28.61) | 29.83 (29.90) | 30.85 (30.76) |
| GRU, flow 1 | 25.98 (25.85) | 27.53 (27.42) | 29.43 (29.30) | 31.02 (30.89) |
| MLP, flow 0 | 25.06 (25.10) | 26.24 (26.20) | 27.38 (27.18) | 28.31 (28.05) |
| MLP, flow 1 | 23.54 (22.89) | 24.96 (24.33) | 26.69 (26.14) | 28.13 (27.76) |

On all 10 flows, for both models, validation and test PSNR are highest at 1, the largest weight tried. Means over the 10
flows at weight 1: GRU 29.92, MLP 26.70 (interpolation 27.05, interpolation moved along the flow 28.44). Hence
`icml2_02b_transport_wide` (weights 3 and 10) before the finals.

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
